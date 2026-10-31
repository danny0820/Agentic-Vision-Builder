'use client';

import {
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type CSSProperties,
  type PointerEvent,
  type ReactNode,
  type Ref,
} from 'react';
import { createPortal } from 'react-dom';
import {
  Bot,
  CircleAlert,
  CircleCheck,
  Grip,
  Hand,
  LoaderCircle,
  Maximize2,
  MessageCircleQuestionMark,
  Minus,
  Pause,
} from 'lucide-react';
import { useAgentConversation } from '@/components/agent-conversation-provider';
import { resolveAgentAnchor } from '@/lib/agent-bridge';
import { useAgentUi } from '@/lib/agent-ui-store';
import {
  isRunLive,
  runControl,
  runFocusText,
  runTodoProgress,
} from '@/lib/agent-activity';
import './agent-floating-window.css';

type Bounds = { x: number; y: number; width: number; height: number };
type Box = { left: number; top: number; right: number; bottom: number };
// The operating bar's box and the viewport height it was measured in.
type BarBox = Box & { viewport: number };

// The spotlight clears between steps (cursor travel, release after each
// command); the window stays aside this long so it does not slide back and
// forth while Gemini works in the same area.
const DODGE_LINGER_MS = 1500;
// Space kept between the window and the operating bar.
const BAR_GAP = 8;
// Below this much free room the window stays put rather than shrink further.
const MIN_CLEAR_HEIGHT = 240;

export function clampAgentBounds(
  bounds: Bounds,
  width: number,
  height: number,
): Bounds {
  const availableWidth = Math.max(0, width - 32);
  const availableHeight = Math.max(0, height - 32);
  const nextWidth = Math.min(
    availableWidth,
    Math.max(Math.min(320, availableWidth), bounds.width),
  );
  const nextHeight = Math.min(
    availableHeight,
    Math.max(Math.min(360, availableHeight), bounds.height),
  );
  return {
    width: nextWidth,
    height: nextHeight,
    x: Math.max(16, Math.min(bounds.x, width - nextWidth - 16)),
    y: Math.max(16, Math.min(bounds.y, height - nextHeight - 16)),
  };
}
function resizeFromTopLeft(bounds: Bounds, dx: number, dy: number): Bounds {
  const right = bounds.x + bounds.width;
  const bottom = bounds.y + bounds.height;
  const width = Math.min(
    right - 16,
    Math.max(Math.min(320, right - 16), bounds.width - dx),
  );
  const height = Math.min(
    bottom - 16,
    Math.max(Math.min(360, bottom - 16), bounds.height - dy),
  );
  return { x: right - width, y: bottom - height, width, height };
}
// Where the window opens: the bottom-right corner at the standard size.
function cornerBounds(width: number, height: number): Bounds {
  return clampAgentBounds(
    { x: width - 416, y: height - 536, width: 400, height: 520 },
    width,
    height,
  );
}

function covers(bounds: Bounds, target: Box, margin = 14) {
  return (
    bounds.x < target.right + margin &&
    bounds.x + bounds.width > target.left - margin &&
    bounds.y < target.bottom + margin &&
    bounds.y + bounds.height > target.top - margin
  );
}

// When Gemini points at an element under the window, the nearest free spot
// that keeps the whole element visible; null when nothing has to move.
function dodgeBounds(
  bounds: Bounds,
  target: Box,
  width: number,
  height: number,
  ceiling: number,
) {
  if (!covers(bounds, target)) return null;
  // Stay below the top bar (and the Agent operating bar) so the main tabs and
  // the run controls remain reachable.
  const top = Math.min(ceiling, Math.max(16, height - bounds.height - 16));
  const left = 16;
  const right = width - bounds.width - 16;
  const bottom = height - bounds.height - 16;
  const candidates = [
    { x: left, y: bounds.y },
    { x: right, y: bounds.y },
    { x: bounds.x, y: top },
    { x: bounds.x, y: bottom },
    { x: left, y: top },
    { x: right, y: top },
    { x: left, y: bottom },
    { x: right, y: bottom },
  ]
    .map((spot) => clampAgentBounds({ ...bounds, ...spot }, width, height))
    .filter((spot) => !covers(spot, target))
    .sort(
      (a, b) =>
        Math.hypot(a.x - bounds.x, a.y - bounds.y) -
        Math.hypot(b.x - bounds.x, b.y - bounds.y),
    );
  return candidates[0] ?? null;
}

function sameBar(a: BarBox | null, b: BarBox | null) {
  return (
    a === b ||
    (!!a &&
      !!b &&
      a.left === b.left &&
      a.top === b.top &&
      a.right === b.right &&
      a.bottom === b.bottom &&
      a.viewport === b.viewport)
  );
}

// Where the operating bar sits while a run is active. It is fixed above the
// window and docks to the bottom, wraps or collapses as the run goes on, so
// it is measured on a short interval like the bar's own dock check.
function useOperatingBar(active: boolean) {
  const [bar, setBar] = useState<BarBox | null>(null);
  useEffect(() => {
    if (!active) return;
    const measure = () => {
      const rect = document
        .querySelector('.agent-op-bar')
        ?.getBoundingClientRect();
      const next =
        rect && rect.width && rect.height
          ? {
              left: Math.floor(rect.left),
              top: Math.floor(rect.top),
              right: Math.ceil(rect.right),
              bottom: Math.ceil(rect.bottom),
              viewport: window.innerHeight,
            }
          : null;
      setBar((current) => (sameBar(current, next) ? current : next));
    };
    measure();
    const timer = setInterval(measure, 400);
    window.addEventListener('resize', measure);
    return () => {
      clearInterval(timer);
      window.removeEventListener('resize', measure);
    };
  }, [active]);
  return active ? bar : null;
}

// Keeps the titlebar and the composer (with 停止) out from under the
// operating bar: the window starts below a bar at the top and ends above a
// bar docked at the bottom. Only a window the bar actually crosses moves.
function clearOfBar(bounds: Bounds, bar: BarBox | null): Bounds {
  if (!bar || bar.right <= bounds.x || bar.left >= bounds.x + bounds.width)
    return bounds;
  if (bar.top + bar.bottom < bar.viewport) {
    const top = bar.bottom + BAR_GAP;
    const room = bar.viewport - top - 16;
    if (bounds.y >= top || room < MIN_CLEAR_HEIGHT) return bounds;
    return { ...bounds, y: top, height: Math.min(bounds.height, room) };
  }
  const bottom = bar.top - BAR_GAP;
  const room = bottom - 16;
  if (bounds.y + bounds.height <= bottom || room < MIN_CLEAR_HEIGHT)
    return bounds;
  const height = Math.min(bounds.height, room);
  return { ...bounds, y: Math.max(16, bottom - height), height };
}

// Phone widths: the window spans the bottom of the screen, so it shrinks
// below a bar at the top or lifts above a bar docked at the bottom.
function narrowPlacement(height: number, bar: BarBox | null): CSSProperties {
  if (!bar) return { height };
  if (bar.top + bar.bottom < bar.viewport) {
    const room = bar.viewport - bar.bottom - BAR_GAP - 16;
    return room < MIN_CLEAR_HEIGHT
      ? { height }
      : { height: Math.min(height, room) };
  }
  const room = bar.top - BAR_GAP - 16;
  return room < MIN_CLEAR_HEIGHT
    ? { height }
    : {
        height: Math.min(height, room),
        bottom: bar.viewport - bar.top + BAR_GAP,
      };
}

export default function AgentFloatingWindow({
  open,
  onMinimize,
  onExpand,
  children,
}: {
  open: boolean;
  onMinimize: () => void;
  onExpand: () => void;
  children: ReactNode;
}) {
  const [bounds, setBounds] = useState<Bounds>({
    x: 16,
    y: 16,
    width: 400,
    height: 520,
  });
  const [narrow, setNarrow] = useState(false);
  // Movement animates only after the first placement and never while you drag.
  const [settled, setSettled] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [dodge, setDodge] = useState<{ anchor: string; bounds: Bounds } | null>(
    null,
  );
  const spotlight = useAgentUi((state) => state.spotlight);
  const running = useAgentUi((state) => !!state.activeRun);
  const bar = useOperatingBar(open && running);
  const aside = useRef<HTMLElement>(null);
  const dismissed = useRef<string | null>(null);
  // Until you move or resize the window it stays in the bottom-right corner
  // as the viewport changes; after that it stays where you put it.
  const placed = useRef(false);
  const gesture = useRef<{
    mode: 'move' | 'resize';
    x: number;
    y: number;
    bounds: Bounds;
  } | null>(null);
  useEffect(() => {
    function resize() {
      setNarrow(window.innerWidth < 640);
      if (!placed.current)
        setBounds(cornerBounds(window.innerWidth, window.innerHeight));
      else
        setBounds((current) =>
          clampAgentBounds(current, window.innerWidth, window.innerHeight),
        );
    }
    let settle = 0;
    const frame = requestAnimationFrame(() => {
      resize();
      settle = requestAnimationFrame(() => setSettled(true));
    });
    window.addEventListener('resize', resize);
    return () => {
      cancelAnimationFrame(frame);
      cancelAnimationFrame(settle);
      window.removeEventListener('resize', resize);
    };
  }, []);
  // The window appears (from the launcher or 返回剛才工作頁) and the button
  // you used is gone: focus continues in its composer instead of <body>.
  // Touch screens focus the window itself, so no keyboard pops up; focus
  // that is still somewhere on the page (e.g. a main tab) stays put.
  useEffect(() => {
    if (!open) return;
    const frame = requestAnimationFrame(() => {
      const active = document.activeElement;
      if (active && active !== document.body) return;
      const target = window.matchMedia('(pointer: coarse)').matches
        ? aside.current
        : aside.current?.querySelector<HTMLElement>('#agent-prompt');
      target?.focus({ preventScroll: true });
    });
    return () => cancelAnimationFrame(frame);
  }, [open]);
  // Step aside when the element Gemini spotlights sits under the window.
  useEffect(() => {
    const anchor = spotlight?.anchor ?? null;
    if (dismissed.current && dismissed.current !== anchor)
      dismissed.current = null;
    if (!open || narrow || (anchor && dismissed.current === anchor)) {
      setDodge(null);
      return;
    }
    if (!anchor) {
      const timer = setTimeout(() => setDodge(null), DODGE_LINGER_MS);
      return () => clearTimeout(timer);
    }
    const measure = () => {
      const element = resolveAgentAnchor(anchor);
      if (!element) return;
      const rect = element.getBoundingClientRect();
      if (!rect.width && !rect.height) return;
      const barRect = document
        .querySelector('.agent-op-bar')
        ?.getBoundingClientRect();
      const next = dodgeBounds(
        bounds,
        rect,
        window.innerWidth,
        window.innerHeight,
        Math.max(
          72,
          barRect && barRect.height ? Math.ceil(barRect.bottom) + 12 : 0,
        ),
      );
      setDodge(next ? { anchor, bounds: next } : null);
    };
    // Measure once the page has switched, then again after layout settles.
    const frame = requestAnimationFrame(measure);
    const timer = setTimeout(measure, 480);
    return () => {
      cancelAnimationFrame(frame);
      clearTimeout(timer);
    };
  }, [open, narrow, spotlight, bounds]);
  const shown = clearOfBar(dodge?.bounds ?? bounds, bar);
  function start(event: PointerEvent<HTMLElement>, mode: 'move' | 'resize') {
    if (narrow || event.button !== 0) return;
    if (
      mode === 'move' &&
      (event.target as HTMLElement).closest('button,select')
    )
      return;
    // Moving the window yourself keeps it where you put it for this target.
    if (dodge) {
      dismissed.current = dodge.anchor;
      setDodge(null);
      placed.current = true;
    }
    if (shown !== bounds) setBounds(shown);
    gesture.current = {
      mode,
      x: event.clientX,
      y: event.clientY,
      bounds: shown,
    };
    setDragging(true);
    event.currentTarget.setPointerCapture(event.pointerId);
    event.preventDefault();
  }
  function move(event: PointerEvent<HTMLElement>) {
    const current = gesture.current;
    if (!current) return;
    const dx = event.clientX - current.x,
      dy = event.clientY - current.y;
    if (dx || dy) placed.current = true;
    if (current.mode === 'resize') {
      setBounds(resizeFromTopLeft(current.bounds, dx, dy));
      return;
    }
    setBounds(
      clampAgentBounds(
        {
          ...current.bounds,
          x: current.bounds.x + dx,
          y: current.bounds.y + dy,
        },
        window.innerWidth,
        window.innerHeight,
      ),
    );
  }
  function end() {
    gesture.current = null;
    setDragging(false);
  }
  function size(width: number, height: number) {
    placed.current = true;
    setBounds((current) =>
      clampAgentBounds(
        { ...current, width, height },
        window.innerWidth,
        window.innerHeight,
      ),
    );
  }
  if (!open) return null;
  const classes = [
    'agent-floating-window',
    narrow && 'is-narrow',
    settled && !dragging && 'is-settled',
    dodge && 'is-dodging',
  ]
    .filter(Boolean)
    .join(' ');
  return (
    <aside
      ref={aside}
      className={classes}
      aria-label="JARVIS小視窗"
      data-agent-ui=""
      // Focus lands here on touch screens when the window opens.
      tabIndex={-1}
      style={
        narrow
          ? narrowPlacement(bounds.height, bar)
          : {
              left: shown.x,
              top: shown.y,
              width: shown.width,
              height: shown.height,
            }
      }
    >
      <header
        className="agent-floating-titlebar"
        onPointerDown={(event) => start(event, 'move')}
        onPointerMove={move}
        onPointerUp={end}
        onPointerCancel={end}
      >
        <Bot size={16} />
        <strong>J.A.R.V.I.S.</strong>
        {dodge && <output className="agent-floating-note">已讓出位置</output>}
        <select
          aria-label="助理視窗大小"
          defaultValue="default"
          onChange={(event) => {
            const value = event.target.value;
            size(
              value === 'small' ? 320 : value === 'large' ? 560 : 400,
              value === 'small' ? 360 : value === 'large' ? 680 : 520,
            );
          }}
        >
          <option value="small">小</option>
          <option value="default">標準</option>
          <option value="large">大</option>
        </select>
        <button
          type="button"
          aria-label="放大為完整對話頁"
          title="放大為完整對話頁"
          onClick={onExpand}
        >
          <Maximize2 size={15} />
        </button>
        <button
          type="button"
          aria-label="收合 J.A.R.V.I.S."
          title="收合 J.A.R.V.I.S."
          onClick={onMinimize}
        >
          <Minus size={16} />
        </button>
      </header>
      <div className="agent-floating-content">{children}</div>
      {!narrow && (
        <button
          type="button"
          className="agent-floating-resize"
          aria-label="從左上角調整助理視窗大小，使用方向鍵"
          title="拖曳左上角調整大小"
          onPointerDown={(event) => start(event, 'resize')}
          onPointerMove={move}
          onPointerUp={end}
          onPointerCancel={end}
          onKeyDown={(event) => {
            const delta = event.shiftKey ? 40 : 10;
            if (
              !['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(
                event.key,
              )
            )
              return;
            event.preventDefault();
            placed.current = true;
            setBounds((current) =>
              resizeFromTopLeft(
                current,
                event.key === 'ArrowLeft'
                  ? -delta
                  : event.key === 'ArrowRight'
                    ? delta
                    : 0,
                event.key === 'ArrowUp'
                  ? -delta
                  : event.key === 'ArrowDown'
                    ? delta
                    : 0,
              ),
            );
          }}
        >
          <Grip size={13} />
        </button>
      )}
    </aside>
  );
}

// The minimized pill keeps reporting the run: what Gemini is doing, plan
// progress, and when it is your turn. A finished run's result is announced
// only until you have seen it in the conversation.
export function AgentLauncher({
  onOpen,
  ref,
}: {
  onOpen: () => void;
  ref?: Ref<HTMLButtonElement>;
}) {
  const { agentRun, seenRuns } = useAgentConversation();
  const run = agentRun.run;
  const live = isRunLive(run);
  const control = runControl(run, {
    stopping: agentRun.stopping,
    pausing: agentRun.pausing,
  });
  const unseen = !!run && !live && !seenRuns.includes(run.id);
  const progress = run ? runTodoProgress(run) : { done: 0, total: 0 };
  const pending = live ? run?.pending : null;
  const state = agentRun.starting
    ? 'working'
    : !run
      ? 'idle'
      : control
        ? 'working'
        : run.status === 'awaiting_user'
          ? 'attention'
          : run.status === 'paused'
            ? 'paused'
            : live
              ? 'working'
              : !unseen
                ? 'idle'
                : run.status === 'completed'
                  ? 'done'
                  : run.status === 'failed' || run.status === 'interrupted'
                    ? 'error'
                    : 'idle';
  const title = agentRun.starting
    ? 'J.A.R.V.I.S. 啟動中'
    : control === 'cancel'
      ? '停止中'
      : control === 'pause'
        ? '正在暫停'
        : state === 'attention'
          ? pending?.kind === 'question'
            ? '等你回答'
            : '等你操作'
          : state === 'paused'
            ? '已暫停'
            : state === 'working'
              ? 'J.A.R.V.I.S. 正在操作'
              : state === 'done'
                ? '任務完成'
                : state === 'error'
                  ? '任務未完成'
                  : 'J.A.R.V.I.S.';
  // The title already names the state; the detail says what it is about.
  const detail =
    run && live
      ? control
        ? '等 J.A.R.V.I.S. 這一步回來'
        : pending?.kind === 'question'
          ? pending.question
          : pending?.kind === 'handoff'
            ? pending.message
            : run.status === 'paused'
              ? run.pause?.reason === 'client_timeout'
                ? '畫面連線中斷，開啟後按「繼續」'
                : '開啟後按「繼續」接著執行'
              : runFocusText(run)
      : state === 'done' || state === 'error'
        ? '點擊查看結果'
        : '';
  const Icon =
    state === 'working'
      ? LoaderCircle
      : state === 'attention'
        ? pending?.kind === 'question'
          ? MessageCircleQuestionMark
          : Hand
        : state === 'paused'
          ? Pause
          : state === 'done'
            ? CircleCheck
            : state === 'error'
              ? CircleAlert
              : Bot;
  const counted = live && progress.total > 0;
  const label = [
    '開啟 J.A.R.V.I.S.',
    state === 'idle' ? '' : title,
    detail,
    counted ? `計畫 ${progress.done} / ${progress.total}` : '',
  ]
    .filter(Boolean)
    .join('，');
  return (
    <button
      ref={ref}
      type="button"
      className="agent-launcher"
      data-state={state}
      data-agent-ui=""
      onClick={onOpen}
      aria-label={label}
      title={detail || undefined}
    >
      <span className="agent-launcher-icon" aria-hidden>
        <Icon
          size={18}
          className={state === 'working' ? 'agent-activity-spinner' : undefined}
        />
      </span>
      <span className="agent-launcher-text" aria-hidden>
        <span className="agent-launcher-title">{title}</span>
        {detail && <span className="agent-launcher-detail">{detail}</span>}
      </span>
      {counted && (
        <span className="agent-launcher-count" aria-hidden>
          {progress.done}/{progress.total}
        </span>
      )}
      {(state === 'done' || state === 'error') && <i aria-hidden />}
      {counted && (
        <span
          className="agent-launcher-progress"
          aria-hidden
          style={
            {
              '--progress': progress.done / progress.total,
            } as CSSProperties
          }
        />
      )}
    </button>
  );
}

const subscribeNothing = () => () => undefined;

// The top bar's status strip, where the minimized launcher rests: no page
// control sits there, unlike the workspace corners below (the label
// inspector's 刪除圖片, canvas controls). Without it the launcher floats in
// the bottom-right corner.
const topbarSlot = () =>
  document.querySelector<HTMLElement>('.topbar .top-status');

export function AgentSurface({
  full,
  open,
  onOpen,
  onMinimize,
  onExpand,
  onReturn,
  children,
}: {
  full: boolean;
  open: boolean;
  onOpen: () => void;
  onMinimize: () => void;
  onExpand: () => void;
  onReturn?: () => void;
  children: ReactNode;
}) {
  const launcher = useRef<HTMLButtonElement>(null);
  // Minimizing removes the focused button with the window; the launcher
  // that replaces it takes focus instead of <body>.
  const focusLauncher = useRef(false);
  // The launcher appears once the page has hydrated and its slot is known,
  // so it never flashes in the corner first.
  const client = useSyncExternalStore(
    subscribeNothing,
    () => true,
    () => false,
  );
  const slot = useSyncExternalStore(subscribeNothing, topbarSlot, () => null);
  useEffect(() => {
    if (open || full || !focusLauncher.current) return;
    focusLauncher.current = false;
    launcher.current?.focus({ preventScroll: true });
  }, [open, full]);
  if (full)
    return (
      <div className="agent-workspace">
        {onReturn && (
          <button
            type="button"
            className="secondary agent-return-workspace"
            onClick={onReturn}
          >
            返回剛才工作頁
          </button>
        )}
        {children}
      </div>
    );
  const pill = <AgentLauncher ref={launcher} onOpen={onOpen} />;
  return (
    <>
      {!open && client && (slot ? createPortal(pill, slot) : pill)}
      <AgentFloatingWindow
        open={open}
        onMinimize={() => {
          focusLauncher.current = true;
          onMinimize();
        }}
        onExpand={onExpand}
      >
        {children}
      </AgentFloatingWindow>
    </>
  );
}
