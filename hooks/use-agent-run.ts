'use client';

// Drives one Agent conversation in the browser: starts runs, long-polls their
// events, executes client steps on the real UI (ghost cursor + spotlight, the
// same code path as your own clicks), prepares handoffs, and mirrors the live
// run into useAgentUi for the operating overlays.

import { useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import { api } from '@/lib/inspection';
import {
  collectAgentView,
  followAgentWork,
  getAgentCommand,
  HANDOFF_TARGETS,
  navigateAgent,
  prepareHandoff,
  resolveAgentAnchor,
  subscribeAgentHandoff,
  waitForAgentCommand,
  type AgentCommandContext,
  type AgentCommandResult,
  type AgentWork,
} from '@/lib/agent-bridge';
import {
  isRunActive,
  reduceRun,
  type AgentPage,
  type ClientPending,
  type HandoffPending,
  type HandoffTarget,
  type RunEvent,
  type RunEventsResponse,
  type RunSnapshot,
  type RunStep,
  type RunView,
} from '@/lib/agent-run';
import {
  useAgentUi,
  type AgentRunControls,
  type AgentSpotlight,
} from '@/lib/agent-ui-store';

export type AgentRunController = {
  conversationId: string;
  runs: RunSnapshot[]; // this conversation, oldest first
  run: RunSnapshot | null; // latest run
  starting: boolean;
  // The conversation's history is still being fetched.
  loading: boolean;
  // 停止/暫停 was pressed and the run has not stopped/paused yet; the server
  // applies it once Gemini's current call or tool returns.
  stopping: boolean;
  pausing: boolean;
  error: string;
  start(input: {
    message: string;
    files: File[];
    allowImages: boolean;
  }): Promise<boolean>;
  answer(stepId: string, answer: string): Promise<void>;
  skipHandoff(stepId: string): Promise<void>;
  pause(): Promise<void>;
  resume(): Promise<void>;
  cancel(): Promise<void>;
  reset(): void; // new conversation id, clears runs
  refocus(anchor: string | null, label?: string): void; // re-spotlight a step's anchor from the timeline
};

type StartInput = Parameters<AgentRunController['start']>[0];

const CONVERSATION_PREFIX = 'inspectflow:agent-conversation:';
// sessionStorage: conversation whose run is still operating this tab, so a
// reload or project switch never loses track of it.
const LIVE_CONVERSATION_KEY = 'inspectflow:agent-live-conversation';
// sessionStorage: per-step outcomes, so every step is reported exactly once.
const STEP_PREFIX = 'inspectflow:agent-step:';
const CONVERSATION_ID = /^[A-Za-z0-9_-]{8,80}$/;

const MAX_MESSAGE = 4000;
const MAX_FILES = 4;
const MAX_RUNS = 20;
const MAX_VIEW_CHARS = 23000;
const MAX_RESULT_CHARS = 18000;
const POLL_WAIT_S = 15;
const BACKOFF_MS = [1000, 2000, 4000, 8000, 15000];
// The server's client timeout when the command names none; a stuck handler
// reports this much before it.
const CLIENT_TIMEOUT_S = 45;
const COMMAND_MARGIN_MS = 5000;
const ANCHOR_WAIT_MS = 600;
const CHANGES_LINGER_MS = 6000;
const FINISHED_FLASH_MS = 2800;
const FRESH_EVENT_S = 6;

// Pacing of visible actions; reduced motion skips the travel and lock waits.
const PACE = {
  travel: 420, // ghost cursor flight to the target
  lock: 250, // spotlight lock-on before the command runs
  settle: 200, // pause after a visible change
  click: 380, // click ripple lifetime
  show: 1600, // ui.focus / refocus highlight
  release: 1400, // act spotlight lingers after a command
} as const;

// A paused step may finish what it already started; its real outcome is
// reported instead of a guess when it ends within this grace.
const PAUSE_GRACE_MS = 1500;
// 繼續 waits at most this long for that outcome to be reported first.
const RESUME_WAIT_MS = PAUSE_GRACE_MS + 2000;
// A handoff report gives up after this many server errors (5xx).
const MAX_SERVER_ERRORS = 5;
// Web Lock held by the one tab that operates a run's client steps.
const LEASE_PREFIX = 'inspectflow-agent-run:';

const PAUSED_STEP_ERROR =
  '你暫停了 J.A.R.V.I.S.，這一步沒有完成；繼續後會先確認畫面狀態';
const INTERRUPTED_STEP_ERROR =
  '畫面在執行這一步時重新整理或關閉，這一步沒有完成；請先確認目前畫面狀態';
const RELOADED_STEP_ERROR =
  '畫面重新整理過，這一步沒有執行；未保存的修改可能已遺失，請先確認目前畫面狀態';
const OFFLINE_ERROR = '無法連線到 InspectFlow 服務，正在重新連線…';
const PROJECT_MISMATCH_ERROR =
  '你已切換到其他專案，這一步沒有執行；請切回原專案，或讓我用 project.open 開啟目前的專案。';
const HANDOFF_PROJECT_HINT =
  '你已切換到其他專案；請切回原專案再完成這一步，或按「略過」。';

// Client commands that never touch the open project's drafts, so they run
// whichever project is open (project.open is how a run changes projects).
const PROJECT_FREE_COMMANDS = new Set([
  'project.open',
  'ui.navigate',
  'ui.read_view',
  'ui.focus',
  'label.open',
  'label.next',
]);
// Handoffs that do not act on the run's project: creating one, and labeling
// (annotation datasets are independent of projects).
const PROJECT_FREE_HANDOFFS = new Set<HandoffTarget>([
  'project.create',
  'label.save',
  'label.upload',
  'label.create_dataset',
]);
// Buttons a handoff's preparer may point at before the requested one (the
// other mode tab, an upload, an earlier stage, a draft to save first) and the
// action your click on them reports. Completing it points at the next button;
// nothing else you do moves the page.
// Closing buttons of your node dialog a handoff points at first: closing it
// any way (完成, 取消, outside) moves the handoff on to its button.
const DIALOG_EXITS = new Set(['node-dialog.save', 'node-dialog.done']);
// A handoff at a button that opens a dialog points at the dialog's apply
// button while you have it open.
const DIALOG_APPLY: Partial<Record<string, string>> = {
  'pipeline.node-dialog.open': 'pipeline.node-dialog.apply',
};
const HANDOFF_STEP_ANCHORS: Partial<Record<string, HandoffTarget>> = {
  'project.save': 'project.save',
  // 套用並保存 in your own node dialog saves the whole draft.
  'node-dialog.save': 'project.save',
  'flow.mode.train': 'flow.mode_train',
  'flow.mode.inference': 'flow.mode_inference',
  'images.upload': 'images.upload',
  'node-dialog.open': 'images.upload',
  'flow.inspector': 'images.upload',
  'training.start': 'training.start',
  'calibration.run': 'calibration.run',
  'calibration.save': 'calibration.save',
  'publish.save': 'version.publish',
  'pipeline.save': 'pipeline.save',
  'custom.save': 'custom_node.save',
  'label.create-dataset': 'label.create_dataset',
};

// ---------------------------------------------------------------------------
// Signals for the operating overlay (connection state, finished-run flash)

export type AgentRunSignals = {
  // Long polling lost the service and is retrying.
  offline: boolean;
  // The run that just ended while you watched; shown briefly by the bar.
  finished: RunSnapshot | null;
  // 停止/暫停 is waiting for Gemini's current step (see AgentRunController).
  stopping: boolean;
  pausing: boolean;
  // Another tab operates this run's steps; this one mirrors it.
  remote: boolean;
};

const IDLE_SIGNALS: AgentRunSignals = {
  offline: false,
  finished: null,
  stopping: false,
  pausing: false,
  remote: false,
};
let signals = IDLE_SIGNALS;
const signalListeners = new Set<() => void>();

function publishSignals(patch: Partial<AgentRunSignals>) {
  const next = { ...signals, ...patch };
  const keys = Object.keys(next) as (keyof AgentRunSignals)[];
  if (keys.every((key) => next[key] === signals[key])) return;
  signals = next;
  signalListeners.forEach((listener) => listener());
}

function subscribeSignals(listener: () => void) {
  signalListeners.add(listener);
  return () => {
    signalListeners.delete(listener);
  };
}

export function useAgentRunSignals() {
  return useSyncExternalStore(
    subscribeSignals,
    () => signals,
    () => IDLE_SIGNALS,
  );
}

// ---------------------------------------------------------------------------
// Storage

type Storage = 'local' | 'session';

function readStorage(kind: Storage, key: string) {
  try {
    return (kind === 'local' ? localStorage : sessionStorage).getItem(key);
  } catch {
    return null;
  }
}

function writeStorage(kind: Storage, key: string, value: string | null) {
  try {
    const target = kind === 'local' ? localStorage : sessionStorage;
    if (value === null) target.removeItem(key);
    else target.setItem(key, value);
  } catch {
    // Storage is optional (private mode, quota); in-memory state still works.
  }
}

function newConversationId() {
  const random =
    typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
      ? crypto.randomUUID()
      : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
  return `c-${random}`;
}

function readConversation(projectKey: string) {
  const value = readStorage('local', CONVERSATION_PREFIX + projectKey);
  return value && CONVERSATION_ID.test(value) ? value : null;
}

function storeConversation(projectKey: string, conversationId: string) {
  writeStorage('local', CONVERSATION_PREFIX + projectKey, conversationId);
  return conversationId;
}

// Reports set `reloaded` once after the tab reloaded (see reloadedRun).
type ClientResultBody = {
  step_id: string;
  ok: boolean;
  summary: string;
  data: Record<string, unknown>;
  error: string | null;
  reloaded?: boolean;
};

type HandoffBody = {
  step_id: string;
  outcome: 'done' | 'skipped';
  data: Record<string, unknown>;
  reloaded?: boolean;
};

type StepRecord =
  | { kind: 'started' }
  | { kind: 'client'; body: ClientResultBody }
  | { kind: 'handoff'; body: HandoffBody };

const stepKey = (runId: string, stepId: string) =>
  `${STEP_PREFIX}${runId}:${stepId}`;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isStepRecord(value: unknown): value is StepRecord {
  if (!isRecord(value)) return false;
  if (value.kind === 'started') return true;
  const body = value.body;
  if (!isRecord(body) || typeof body.step_id !== 'string') return false;
  if (value.kind === 'client') return typeof body.ok === 'boolean';
  if (value.kind === 'handoff')
    return body.outcome === 'done' || body.outcome === 'skipped';
  return false;
}

function readStepRecord(runId: string, stepId: string) {
  const raw = readStorage('session', stepKey(runId, stepId));
  if (!raw) return null;
  try {
    const value: unknown = JSON.parse(raw);
    return isStepRecord(value) ? value : null;
  } catch {
    return null;
  }
}

function writeStepRecord(runId: string, stepId: string, record: StepRecord) {
  writeStorage('session', stepKey(runId, stepId), JSON.stringify(record));
}

// One per page load. Kept with a run's step records: the load whose draft
// the run's steps edited in this tab. It moves to a new load when that load
// runs a step, or once its report that the page reloaded was delivered.
const PAGE_LOAD = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
const loadKey = (runId: string) => stepKey(runId, 'load');

// An earlier load of this tab ran the run's client steps: the page reloaded
// since, and its unsaved draft, with the edits those steps made, is gone.
function reloadedRun(runId: string) {
  const load = readStorage('session', loadKey(runId));
  return load !== null && load !== PAGE_LOAD;
}

function markRunLoad(runId: string) {
  writeStorage('session', loadKey(runId), PAGE_LOAD);
}

function clearStepRecords(runId: string) {
  try {
    const prefix = `${STEP_PREFIX}${runId}:`;
    const keys: string[] = [];
    for (let index = 0; index < sessionStorage.length; index += 1) {
      const key = sessionStorage.key(index);
      if (key?.startsWith(prefix)) keys.push(key);
    }
    keys.forEach((key) => sessionStorage.removeItem(key));
  } catch {
    // Nothing to clean when storage is unavailable.
  }
}

// ---------------------------------------------------------------------------
// Requests

class RunRequestError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'RunRequestError';
    this.status = status;
  }
}

// Background protocol calls (events, step results, handoffs) need the HTTP
// status to tell "retry later" from "already resolved", so they use this thin
// variant of api(); user actions go through api() itself.
async function request<T>(
  path: string,
  method = 'GET',
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const init: RequestInit = { method, signal };
  if (body !== undefined) {
    init.headers = { 'Content-Type': 'application/json' };
    init.body = JSON.stringify(body);
  }
  let response: Response;
  try {
    response = await fetch('/api' + path, init);
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new RunRequestError('無法連線到 InspectFlow 服務', 0);
  }
  if (!response.ok) {
    const data: unknown = await response.json().catch(() => null);
    const detail = isRecord(data) ? data.detail : undefined;
    throw new RunRequestError(
      typeof detail === 'string' && detail
        ? detail
        : `請求失敗（HTTP ${response.status}）`,
      response.status,
    );
  }
  return (await response.json()) as T;
}

const statusOf = (error: unknown) =>
  error instanceof RunRequestError ? error.status : -1;

// 409 also means "the run lock is busy"; that one is worth retrying.
const isBusy = (error: unknown) =>
  error instanceof Error && error.message.includes('正在處理');

function errorText(error: unknown, fallback: string) {
  // fetch() rejects with a bare TypeError when the service is unreachable.
  if (error instanceof TypeError)
    return '無法連線到 InspectFlow 服務，請確認服務已啟動';
  return error instanceof Error && error.message ? error.message : fallback;
}

const backoff = (attempt: number) =>
  BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)];

function abortError(signal?: AbortSignal) {
  return new DOMException(
    signal?.reason === 'pause' ? PAUSED_STEP_ERROR : '這一步已停止',
    'AbortError',
  );
}

function throwIfAborted(signal?: AbortSignal) {
  if (signal?.aborted) throw abortError(signal);
}

function wait(ms: number, signal?: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    if (signal?.aborted) {
      reject(abortError(signal));
      return;
    }
    const stop = () => {
      clearTimeout(timer);
      reject(abortError(signal));
    };
    const timer = setTimeout(
      () => {
        signal?.removeEventListener('abort', stop);
        resolve();
      },
      Math.max(0, ms),
    );
    signal?.addEventListener('abort', stop, { once: true });
  });
}

// Hidden tabs pause animation frames, which page navigation waits for. The
// Agent waits for you to come back instead of stalling halfway through a
// step; the server's client timeout and 繼續 cover long absences.
function waitForVisible(signal?: AbortSignal) {
  if (typeof document === 'undefined' || document.visibilityState === 'visible')
    return Promise.resolve();
  return new Promise<void>((resolve, reject) => {
    if (signal?.aborted) {
      reject(abortError(signal));
      return;
    }
    const cleanup = () => {
      document.removeEventListener('visibilitychange', check);
      signal?.removeEventListener('abort', stop);
    };
    const check = () => {
      if (document.visibilityState !== 'visible') return;
      cleanup();
      resolve();
    };
    const stop = () => {
      cleanup();
      reject(abortError(signal));
    };
    document.addEventListener('visibilitychange', check);
    signal?.addEventListener('abort', stop, { once: true });
  });
}

// Settles with the handler's result, or rejects once the step is aborted, so
// a handler that ignores its signal can never block the queue. A paused step
// gets a short grace first: what it already changed is then reported as is.
function settleCommand(
  task: Promise<AgentCommandResult>,
  signal: AbortSignal,
  timeoutMs: number,
) {
  return new Promise<AgentCommandResult>((resolve, reject) => {
    if (signal.aborted) {
      reject(abortError(signal));
      return;
    }
    let grace: ReturnType<typeof setTimeout> | undefined;
    const cleanup = () => {
      clearTimeout(timer);
      clearTimeout(grace);
      signal.removeEventListener('abort', onAbort);
    };
    const onAbort = () => {
      if (signal.reason === 'pause') {
        grace = setTimeout(() => {
          cleanup();
          reject(abortError(signal));
        }, PAUSE_GRACE_MS);
        return;
      }
      cleanup();
      reject(abortError(signal));
    };
    const timer = setTimeout(() => {
      cleanup();
      resolve({ ok: false, error: '畫面操作逾時，這一步沒有完成' });
    }, timeoutMs);
    signal.addEventListener('abort', onAbort, { once: true });
    task.then(
      (value) => {
        cleanup();
        resolve(value);
      },
      (error: unknown) => {
        cleanup();
        reject(error);
      },
    );
  });
}

const clip = (value: unknown, length: number) =>
  typeof value === 'string' ? value.slice(0, length) : '';

function jsonLength(value: unknown) {
  try {
    return JSON.stringify(value).length;
  } catch {
    return Number.POSITIVE_INFINITY;
  }
}

function compactData(data: unknown): Record<string, unknown> {
  if (!isRecord(data)) return {};
  if (jsonLength(data) <= MAX_RESULT_CHARS) return data;
  // UI-only keys go first; the model never sees them anyway.
  const modelOnly = Object.fromEntries(
    Object.entries(data).filter(([key]) => !key.startsWith('_')),
  );
  if (jsonLength(modelOnly) <= MAX_RESULT_CHARS) return modelOnly;
  return { truncated: true, note: '結果資料過大，已省略；請改用較小的範圍' };
}

function normalizeResult(value: unknown): AgentCommandResult {
  if (isRecord(value) && typeof value.ok === 'boolean')
    return value as AgentCommandResult;
  return { ok: false, error: '畫面操作沒有回傳結果' };
}

function clientBody(stepId: string, result: AgentCommandResult) {
  const ok = result.ok === true;
  const body: ClientResultBody = {
    step_id: stepId,
    ok,
    summary: clip(result.summary, 300),
    data: compactData(result.data),
    error: ok
      ? null
      : clip(result.error || result.summary || '這一步沒有完成', 400),
  };
  return body;
}

function failedBody(stepId: string, error: string): ClientResultBody {
  return { step_id: stepId, ok: false, summary: '', data: {}, error };
}

// Only flat ids/counts travel back; the server turns ids into short refs.
function handoffFacts(data: Record<string, unknown>) {
  const facts: Record<string, string | number | boolean> = {};
  for (const [key, value] of Object.entries(data).slice(0, 12)) {
    if (typeof value === 'string') facts[key] = value.slice(0, 200);
    else if (typeof value === 'number' && Number.isFinite(value))
      facts[key] = value;
    else if (typeof value === 'boolean') facts[key] = value;
  }
  return facts;
}

// Work a server step started for the page to show (ToolResult.ui.follow).
function followedWork(step: RunStep): AgentWork | null {
  const follow = step.ui?.follow;
  return isRecord(follow) &&
    (follow.kind === 'job' || follow.kind === 'session') &&
    typeof follow.id === 'string' &&
    follow.id
    ? { kind: follow.kind, id: follow.id }
    : null;
}

// The backend validates RunView strictly; keep the payload inside its limits.
function viewPayload() {
  const view: RunView = collectAgentView();
  const compact: RunView = {
    ...view,
    method: clip(view.method, 40) || null,
    selected_node: clip(view.selected_node, 80) || null,
    flow_chain: Array.isArray(view.flow_chain)
      ? view.flow_chain.slice(0, 40).map(String)
      : [],
  };
  const text = JSON.stringify(compact);
  return text.length <= MAX_VIEW_CHARS
    ? text
    : JSON.stringify({
        ...compact,
        pipeline: null,
        label: null,
        realtime: null,
      });
}

// ---------------------------------------------------------------------------
// Anchors and geometry (shared with the operating overlay)

function prefersReducedMotion() {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

function isShown(element: HTMLElement) {
  if (!element.isConnected) return false;
  const rect = element.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return false;
  return typeof element.checkVisibility === 'function'
    ? element.checkVisibility({ checkVisibilityCSS: true })
    : true;
}

// The anchor's element when it is actually rendered on screen.
export function visibleAgentAnchor(anchor: string | null | undefined) {
  const element = resolveAgentAnchor(anchor);
  return element && isShown(element) ? element : null;
}

// Bottom edge of the sticky command bar; overlays stay below it.
export function agentTopInset() {
  if (typeof document === 'undefined') return 56;
  const topbar = document.querySelector('.topbar');
  const bottom = topbar?.getBoundingClientRect().bottom ?? 56;
  return Math.max(0, Math.round(bottom));
}

// Live version of agentTopInset() for overlays (the bar wraps into two rows
// on narrow screens).
export function useAgentTopInset() {
  const [top, setTop] = useState(56);
  useEffect(() => {
    const measure = () => setTop(agentTopInset());
    const frame = requestAnimationFrame(measure);
    const topbar = document.querySelector('.topbar');
    const observer =
      topbar && typeof ResizeObserver !== 'undefined'
        ? new ResizeObserver(measure)
        : null;
    if (topbar) observer?.observe(topbar);
    window.addEventListener('resize', measure);
    return () => {
      cancelAnimationFrame(frame);
      observer?.disconnect();
      window.removeEventListener('resize', measure);
    };
  }, []);
  return top;
}

export type AgentBox = {
  left: number;
  top: number;
  right: number;
  bottom: number;
};

type Clip = {
  element: HTMLElement;
  x: boolean;
  y: boolean;
  // Only lists you can scroll yourself are scrolled to reveal a target.
  scrollX: boolean;
  scrollY: boolean;
};

// How an anchor sits on screen: the containers that clip it (scrolling
// lists, the React Flow pane) and whether it is pinned chrome (the sticky
// top bar, fixed dialogs and windows) that page scrolling never moves.
export type AgentAnchorFrame = { clips: Clip[]; pinned: boolean };

const SCROLLING = new Set(['auto', 'scroll']);
// Less than this many pixels on screen counts as not shown.
const MIN_SHOWN = 4;

export function agentAnchorFrame(element: HTMLElement): AgentAnchorFrame {
  const clips: Clip[] = [];
  let pinned = false;
  for (
    let node: HTMLElement | null = element;
    node && node !== document.body && node !== document.documentElement;
    node = node.parentElement
  ) {
    const style = getComputedStyle(node);
    if (node !== element) {
      const x = style.overflowX !== 'visible';
      const y = style.overflowY !== 'visible';
      if (x || y)
        clips.push({
          element: node,
          x,
          y,
          scrollX: SCROLLING.has(style.overflowX),
          scrollY: SCROLLING.has(style.overflowY),
        });
    }
    // Containers above a fixed box do not clip it.
    if (style.position === 'fixed') return { clips, pinned: true };
    if (style.position === 'sticky') pinned = true;
  }
  return { clips, pinned };
}

export type AgentVisibility = {
  rect: DOMRect;
  // The part you can actually see; null when nothing shows.
  box: AgentBox | null;
  // Why nothing shows: scrolled out of view ('above'/'below', or 'aside' in
  // a list that scrolls sideways; scrolling brings it back) or cut off where
  // scrolling cannot help ('clipped', e.g. a canvas node panned out of its
  // pane).
  hidden: 'above' | 'below' | 'aside' | 'clipped' | null;
};

// The element's box inside every container that clips it and inside the
// window, below the top bar unless the element is pinned chrome itself.
export function agentVisibility(
  element: HTMLElement,
  frame: AgentAnchorFrame,
  inset = agentTopInset(),
): AgentVisibility {
  const rect = element.getBoundingClientRect();
  let box: AgentBox = {
    left: rect.left,
    top: rect.top,
    right: rect.right,
    bottom: rect.bottom,
  };
  const empty = (value: AgentBox) =>
    value.right - value.left < MIN_SHOWN ||
    value.bottom - value.top < MIN_SHOWN;
  for (const clip of frame.clips) {
    const edge = clip.element.getBoundingClientRect();
    box = {
      left: clip.x ? Math.max(box.left, edge.left) : box.left,
      right: clip.x ? Math.min(box.right, edge.right) : box.right,
      top: clip.y ? Math.max(box.top, edge.top) : box.top,
      bottom: clip.y ? Math.min(box.bottom, edge.bottom) : box.bottom,
    };
    if (!empty(box)) continue;
    const above = rect.bottom <= edge.top;
    const below = rect.top >= edge.bottom;
    let hidden: AgentVisibility['hidden'] = 'clipped';
    if (clip.y && clip.scrollY && (above || below))
      hidden = above ? 'above' : 'below';
    else if (clip.x && clip.scrollX) hidden = 'aside';
    return { rect, box: null, hidden };
  }
  const top = frame.pinned ? 0 : inset;
  box = {
    left: Math.max(box.left, 0),
    right: Math.min(box.right, window.innerWidth),
    top: Math.max(box.top, top),
    bottom: Math.min(box.bottom, window.innerHeight),
  };
  if (!empty(box)) return { rect, box, hidden: null };
  return {
    rect,
    box: null,
    hidden:
      rect.bottom <= top + MIN_SHOWN
        ? 'above'
        : rect.top >= window.innerHeight - MIN_SHOWN
          ? 'below'
          : 'clipped',
  };
}

// Where the ghost cursor's tip rests on an element's visible box.
export function agentHotspot(box: AgentBox) {
  const x = box.left + (box.right - box.left) / 2;
  const y = box.top + Math.min((box.bottom - box.top) / 2, 40);
  return {
    x: Math.min(Math.max(x, 8), window.innerWidth - 8),
    y: Math.min(Math.max(y, 8), window.innerHeight - 8),
  };
}

const ANCHOR_PAGES: [prefix: string, page: AgentPage][] = [
  ['pnode:', 'flow.application'],
  ['pipeline.', 'flow.application'],
  ['custom.', 'flow.application'],
  ['node:', 'flow.models'],
  ['palette:', 'flow.models'],
  ['node-dialog.', 'flow.models'],
  ['flow.', 'flow.models'],
  ['training.', 'flow.models'],
  ['calibration.', 'flow.models'],
  ['publish.', 'flow.models'],
  ['images.', 'flow.models'],
  ['results.', 'flow.models'],
  ['job.', 'flow.models'],
  ['label.', 'label'],
  ['realtime.', 'realtime'],
];

// The page an anchor lives on; null for always-visible chrome (tabs, topbar).
export function pageForAnchor(anchor: string): AgentPage | null {
  const handoff = Object.values(HANDOFF_TARGETS).find(
    (spec) => spec.anchor === anchor,
  );
  if (handoff) return handoff.page === 'any' ? null : handoff.page;
  return (
    ANCHOR_PAGES.find(([prefix]) => anchor.startsWith(prefix))?.[1] ?? null
  );
}

async function waitForAnchor(
  anchor: string,
  timeoutMs: number,
  signal?: AbortSignal,
) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const element = visibleAgentAnchor(anchor);
    if (element || Date.now() >= deadline) return element;
    await wait(80, signal);
  }
}

// Space kept free at the bottom of the viewport for the progress pill.
const BOTTOM_CLEARANCE = 88;

// Scroll offset that brings [start, end] inside [low, high] with a margin;
// a span larger than the view is aligned at its start.
function nearestOffset(start: number, end: number, low: number, high: number) {
  const margin = 8;
  if (start >= low && end <= high) return 0;
  if (start < low || end - start > high - low) return start - low - margin;
  return end - high + margin;
}

// Scrolls the target into view when it is hidden under the top bar, off
// screen or scrolled away inside a list; large elements only need a visible
// slice. Only lists you can scroll yourself and the page are scrolled:
// containers that just clip (overflow: hidden, such as the React Flow pane)
// would shift a canvas under its own transform, so canvases pan their nodes
// into view themselves. Returns true when it scrolled.
export function revealAgentElement(
  element: HTMLElement,
  reduced = prefersReducedMotion(),
) {
  const frame = agentAnchorFrame(element);
  const inset = agentTopInset();
  const { rect, box } = agentVisibility(element, frame, inset);
  const needed = Math.min(rect.height, 48);
  // Buttons must be fully on screen and clear of the bottom edge, where the
  // minimized progress pill sits; otherwise a click can land on the pill.
  const small = rect.height <= 120;
  const bottomLimit = window.innerHeight - BOTTOM_CLEARANCE;
  if (
    box &&
    box.bottom - box.top >= (small ? rect.height - 1 : needed) &&
    (!small || frame.pinned || box.bottom <= bottomLimit)
  )
    return false;
  const behavior: ScrollBehavior = reduced ? 'auto' : 'smooth';
  // How far the inner scrolls move the element, for the outer containers.
  let dx = 0;
  let dy = 0;
  let scrolled = false;
  for (const clip of frame.clips) {
    if (!clip.scrollX && !clip.scrollY) continue;
    const edge = clip.element.getBoundingClientRect();
    const left = clip.scrollX
      ? nearestOffset(rect.left - dx, rect.right - dx, edge.left, edge.right)
      : 0;
    const top = clip.scrollY
      ? nearestOffset(rect.top - dy, rect.bottom - dy, edge.top, edge.bottom)
      : 0;
    if (!left && !top) continue;
    clip.element.scrollBy({ left, top, behavior });
    dx += left;
    dy += top;
    scrolled = true;
  }
  if (!frame.pinned) {
    const low = inset + 8;
    const band = window.innerHeight - low;
    const start = rect.top - dy;
    const shown =
      Math.min(start + rect.height, small ? bottomLimit : window.innerHeight) -
      Math.max(start, low);
    if (shown < (small ? rect.height - 1 : needed)) {
      window.scrollBy({
        top:
          rect.height > band
            ? start - low
            : start + rect.height / 2 - (low + band / 2),
        behavior,
      });
      scrolled = true;
    }
  }
  return scrolled;
}

async function waitForStable(element: HTMLElement, signal?: AbortSignal) {
  let last = '';
  for (let tick = 0; tick < 12; tick += 1) {
    await wait(50, signal);
    const rect = element.getBoundingClientRect();
    const next = `${Math.round(rect.left)}:${Math.round(rect.top)}`;
    if (next === last) return;
    last = next;
  }
}

// The cursor first appears at the operating bar's status light.
function cursorOrigin() {
  const dot = document.querySelector('.agent-op-bar .agent-op-dot');
  const rect = dot?.getBoundingClientRect();
  if (rect && rect.width > 0)
    return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
  return { x: window.innerWidth - 96, y: window.innerHeight - 96 };
}

function sameSpotlight(a: AgentSpotlight | null, b: AgentSpotlight | null) {
  return (
    a === b ||
    (!!a &&
      !!b &&
      a.anchor === b.anchor &&
      a.mode === b.mode &&
      a.label === b.label &&
      a.stepId === b.stepId &&
      a.canSkip === b.canSkip &&
      a.blocked === b.blocked)
  );
}

function mergeRuns(local: RunSnapshot[], remote: RunSnapshot[], id: string) {
  const merged = remote.map((run) => {
    const mine = local.find((item) => item.id === run.id);
    return mine && mine.seq >= run.seq ? mine : run;
  });
  // A run started while the list was loading is not in the response yet.
  const started = local.filter(
    (run) =>
      run.conversation_id === id && !merged.some((item) => item.id === run.id),
  );
  return [...merged, ...started]
    .sort((a, b) => a.created_at - b.created_at)
    .slice(-MAX_RUNS);
}

// ---------------------------------------------------------------------------
// Engine

type EngineState = {
  conversationId: string;
  runs: RunSnapshot[];
  starting: boolean;
  loading: boolean;
  stopping: boolean;
  pausing: boolean;
  error: string;
};

// Loading until the first conversation arrives, so nothing renders an empty
// conversation that is about to be replaced by its history.
const EMPTY_STATE: EngineState = {
  conversationId: '',
  runs: [],
  starting: false,
  loading: true,
  stopping: false,
  pausing: false,
  error: '',
};

type Execution = {
  runId: string;
  stepId: string;
  controller: AbortController;
  // The handler itself has been called (navigation and pointing come first).
  started: boolean;
};

type HandoffWatch = {
  key: string;
  runId: string;
  stepId: string;
  target: HandoffTarget;
  // Project the run was on when it asked; null when it had none.
  projectId: string | null;
  // Anchor named by the server, then the preparer's more specific one.
  requested: string;
  anchor: string;
  message: string;
  prefill: Record<string, string>;
  phase: 'idle' | 'preparing' | 'ready';
  resolved: boolean;
  // You completed the step it pointed at: it points at the next button as
  // soon as J.A.R.V.I.S. may move the page (after 繼續 when paused).
  stepDone: boolean;
  // The button that opened the dialog the handoff now points into.
  opener?: string;
  // Cancels a running preparation and its pointer preroll.
  abort: AbortController;
  unsubscribe: () => void;
};

// The right to operate a run's client steps and handoffs in this tab.
type Lease = { runId: string; held: boolean; release: () => void };

type PointOptions = {
  signal?: AbortSignal;
  // Navigate to the anchor's page when it is not on screen.
  navigate?: boolean;
};

class AgentRunEngine {
  private state: EngineState = EMPTY_STATE;
  private readonly listeners = new Set<() => void>();
  private attached = false;
  private projectKey: string | null = null;
  private projectId: string | null = null;
  private loadToken = 0;
  private loadController: AbortController | null = null;
  private poll: { runId: string; controller: AbortController } | null = null;
  private chain: Promise<void> = Promise.resolve();
  private readonly queued = new Set<string>();
  private execution: Execution | null = null;
  // A pause POST in flight; step results wait for it to be recorded.
  private pauseRequest: Promise<void> | null = null;
  private lease: Lease | null = null;
  private handoff: HandoffWatch | null = null;
  // The handoff whose pointer preroll is running.
  private preroll: HandoffWatch | null = null;
  // Bumped when the page opens another project during a live run.
  private projectEpoch = 0;
  private transientToken = 0;
  private transientShowing = false;
  private endedRunId: string | null = null;
  private livePointer: string | null = null;
  // Runs seen active in this tab whose end has not been shown yet.
  private readonly liveRuns = new Set<string>();
  // Highest snapshot seq merged per run; the event cursor may still lag.
  private readonly merged = new Map<string, number>();
  private releaseTimer: ReturnType<typeof setTimeout> | undefined;
  private clickTimer: ReturnType<typeof setTimeout> | undefined;
  private changesTimer: ReturnType<typeof setTimeout> | undefined;
  private finishedTimer: ReturnType<typeof setTimeout> | undefined;

  readonly subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  readonly getSnapshot = () => this.state;

  readonly getServerSnapshot = () => EMPTY_STATE;

  // ---- lifecycle --------------------------------------------------------

  attach() {
    this.attached = true;
    useAgentUi.getState().setControls(this.controls);
    if (this.projectKey !== null) void this.load();
  }

  detach() {
    this.attached = false;
    this.loadToken += 1;
    this.loadController?.abort();
    this.loadController = null;
    this.poll?.controller.abort();
    this.poll = null;
    // The step stays marked as started; it is reported as interrupted later.
    this.execution?.controller.abort('detach');
    this.queued.clear();
    this.dropHandoff();
    this.releaseLease();
    this.clearTimers();
    this.clearOverlays();
    const ui = useAgentUi.getState();
    if (ui.controls === this.controls) ui.setControls(null);
    publishSignals(IDLE_SIGNALS);
  }

  setProject(projectId: string | null) {
    const key = projectId ?? 'none';
    if (key === this.projectKey) return;
    const previous = this.projectKey;
    this.projectKey = key;
    this.projectId = projectId;
    // A live run keeps its conversation across project switches: Gemini
    // may have asked you to create or open this very project.
    if (previous !== null && (this.state.starting || this.activeRun())) {
      if (!readConversation(key))
        storeConversation(key, this.state.conversationId);
      // Steps refuse to edit another project's drafts; a waiting handoff is
      // pointed at again, or explained, for the project now open.
      this.projectEpoch += 1;
      const watch = this.handoff;
      if (watch && !watch.resolved && watch.phase === 'ready')
        watch.phase = 'idle';
      this.sync();
      return;
    }
    this.switchConversation(
      readConversation(key) ?? storeConversation(key, newConversationId()),
    );
  }

  // ---- controller API ---------------------------------------------------

  readonly start = async (input: StartInput) => {
    const message = input.message.trim().slice(0, MAX_MESSAGE);
    const files = input.files.slice(0, MAX_FILES);
    if ((!message && !files.length) || this.state.starting) return false;
    if (this.activeRun()) {
      this.commit({ error: '這段對話還有進行中的任務，請等它完成或先停止' });
      return false;
    }
    const key = this.projectKey ?? 'none';
    const conversationId = CONVERSATION_ID.test(this.state.conversationId)
      ? this.state.conversationId
      : newConversationId();
    // Continuing a conversation under another project moves it there.
    storeConversation(key, conversationId);
    this.commit({ conversationId, starting: true, error: '' });
    const body = new FormData();
    body.append('message', message);
    body.append('conversation_id', conversationId);
    if (this.projectId) body.append('project_id', this.projectId);
    body.append('view', viewPayload());
    body.append('allow_images', input.allowImages ? 'true' : 'false');
    for (const file of files) body.append('files', file, file.name);
    try {
      const run = await api<RunSnapshot>('/agent/runs', 'POST', body);
      if (this.state.conversationId !== conversationId) {
        // The conversation was reset while the request was in flight.
        void api(`/agent/runs/${run.id}/cancel`, 'POST').catch(() => undefined);
        return false;
      }
      this.liveRuns.add(run.id);
      clearTimeout(this.changesTimer);
      clearTimeout(this.finishedTimer);
      useAgentUi.getState().clearChanges();
      publishSignals({ finished: null });
      this.commit({
        starting: false,
        runs: [
          ...this.state.runs.filter((item) => item.id !== run.id),
          run,
        ].slice(-MAX_RUNS),
      });
      this.sync();
      return true;
    } catch (error) {
      this.commit({
        starting: false,
        error: errorText(error, '無法啟動 J.A.R.V.I.S.'),
      });
      // Another tab may already run in this conversation; pick it up.
      if (this.attached) void this.load();
      return false;
    }
  };

  readonly answer = async (stepId: string, answer: string) => {
    const run = this.activeRun();
    const text = answer.trim().slice(0, 600);
    if (!run || !text) return;
    // Your answer reports a reload too (see executeClient), only once, and
    // only from the tab operating the run: the run's draft is there, not in
    // a duplicated tab or one that no longer operates the run.
    const reloaded = this.holdsLease(run.id) && reloadedRun(run.id);
    try {
      this.merge(
        await api<RunSnapshot>(`/agent/runs/${run.id}/answer`, 'POST', {
          step_id: stepId,
          answer: text,
          ...(reloaded ? { reloaded } : {}),
        }),
      );
      if (reloaded) markRunLoad(run.id);
      this.commit({ error: '' });
    } catch (error) {
      this.commit({ error: errorText(error, '無法送出你的回答') });
    }
  };

  // Rejects when the skip could not be reported, so the card can say so.
  readonly skipHandoff = async (stepId: string) => {
    const watch = this.handoff;
    if (watch && watch.stepId === stepId) {
      await this.resolveHandoff(watch, 'skipped');
      return;
    }
    const run = this.activeRun();
    if (run?.pending?.kind !== 'handoff' || run.pending.step_id !== stepId)
      return;
    try {
      this.merge(
        await request<RunSnapshot>(`/agent/runs/${run.id}/handoff`, 'POST', {
          step_id: stepId,
          outcome: 'skipped',
          data: {},
        }),
      );
    } catch (error) {
      // Resolved elsewhere or the run ended: the server has moved on.
      const status = statusOf(error);
      if (status === 404 || (status === 409 && !isBusy(error))) return;
      this.commit({ error: errorText(error, '無法略過這一步') });
      throw error;
    }
  };

  readonly pause = async () => {
    const run = this.activeRun();
    if (!run) return;
    // Stop the current step right away, even while the run is already
    // paused: a step held back by a hidden tab must not run after you take
    // over.
    this.execution?.controller.abort('pause');
    this.quietOverlays();
    // A stop in progress wins; a connection-timeout pause still becomes
    // yours, so the step's late result no longer resumes the run.
    if (this.state.stopping || this.pauseRequest) return;
    if (run.status === 'paused' && run.pause?.reason !== 'client_timeout')
      return;
    const call = api<RunSnapshot>(`/agent/runs/${run.id}/pause`, 'POST');
    // The interrupted step reports only after the pause is recorded, so the
    // server does not spend a model call in between.
    const settled = call.then(
      () => undefined,
      () => undefined,
    );
    this.pauseRequest = settled;
    this.commit({ pausing: run.status !== 'paused' });
    try {
      this.adoptControl(await call);
      this.commit({ error: '' });
    } catch (error) {
      this.commit({
        pausing: false,
        error: errorText(error, '無法暫停 J.A.R.V.I.S.'),
      });
    } finally {
      if (this.pauseRequest === settled) this.pauseRequest = null;
    }
  };

  readonly resume = async () => {
    const run = this.activeRun();
    if (!run || run.status !== 'paused') return;
    // Continuing from this tab makes it the one that operates the screen,
    // even when another (hidden) tab held the run's steps.
    this.claimLease(run.id, true);
    // The step you paused may still finish within its grace: its outcome is
    // reported first, so 繼續 does not answer it as never run.
    await Promise.race([this.chain, wait(RESUME_WAIT_MS)]);
    try {
      this.merge(
        await api<RunSnapshot>(`/agent/runs/${run.id}/resume`, 'POST'),
      );
      this.commit({ error: '' });
    } catch (error) {
      this.commit({ error: errorText(error, '無法繼續 J.A.R.V.I.S.') });
    }
  };

  readonly cancel = async () => {
    const run = this.activeRun();
    if (!run || this.state.stopping) return;
    this.execution?.controller.abort('cancel');
    this.quietOverlays();
    this.commit({ stopping: true });
    try {
      this.adoptControl(
        await api<RunSnapshot>(`/agent/runs/${run.id}/cancel`, 'POST'),
      );
      this.commit({ error: '' });
    } catch (error) {
      this.commit({
        stopping: false,
        error: errorText(error, '無法停止 J.A.R.V.I.S.'),
      });
      // The run goes on; pick up a step that waited for the stop.
      this.sync();
    }
  };

  readonly reset = () => {
    const run = this.activeRun();
    if (run)
      void api(`/agent/runs/${run.id}/cancel`, 'POST').catch(() => undefined);
    const conversationId = storeConversation(
      this.projectKey ?? 'none',
      newConversationId(),
    );
    this.stopActivity();
    this.setLivePointer(null);
    clearTimeout(this.changesTimer);
    clearTimeout(this.finishedTimer);
    useAgentUi.getState().clearChanges();
    publishSignals({ finished: null });
    this.commit({
      conversationId,
      runs: [],
      starting: false,
      loading: false,
      stopping: false,
      pausing: false,
      error: '',
    });
  };

  readonly refocus = (anchor: string | null, label?: string) => {
    if (!anchor || !this.attached) return;
    const watch = this.handoff;
    if (
      watch &&
      !watch.resolved &&
      (anchor === watch.anchor || anchor === watch.requested)
    ) {
      void this.revealHandoff(watch);
      return;
    }
    // Gemini is moving the cursor right now; do not fight over it.
    if (this.execution) return;
    void this.highlight(anchor, label);
  };

  private readonly controls: AgentRunControls = {
    pause: this.pause,
    resume: this.resume,
    cancel: this.cancel,
    skipHandoff: this.skipHandoff,
  };

  // ---- state ------------------------------------------------------------

  private commit(patch: Partial<EngineState>) {
    this.state = { ...this.state, ...patch };
    if (this.attached)
      publishSignals({
        stopping: this.state.stopping,
        pausing: this.state.pausing,
      });
    this.listeners.forEach((listener) => listener());
  }

  private latest() {
    const runs = this.state.runs;
    return runs.length ? runs[runs.length - 1] : null;
  }

  private activeRun() {
    const run = this.latest();
    return run && isRunActive(run.status) ? run : null;
  }

  private find(runId: string) {
    return this.state.runs.find((run) => run.id === runId) ?? null;
  }

  private replace(run: RunSnapshot) {
    this.commit({
      runs: this.state.runs.map((item) => (item.id === run.id ? run : item)),
    });
  }

  // Applies a snapshot returned by a POST when it is newer than what the
  // event stream already delivered. The event cursor stays where it was, so
  // the long poll still replays the skipped events on top (they are
  // idempotent) and live-only facts such as `thinking` are not lost.
  private merge(snapshot: RunSnapshot) {
    const local = this.find(snapshot.id);
    if (!local) {
      if (snapshot.conversation_id !== this.state.conversationId) return;
      this.commit({ runs: [...this.state.runs, snapshot].slice(-MAX_RUNS) });
    } else {
      // Responses can arrive out of order; never step back to an older one.
      if (snapshot.seq <= Math.max(local.seq, this.merged.get(local.id) ?? 0))
        return;
      this.merged.set(local.id, snapshot.seq);
      this.replace({
        ...snapshot,
        seq: local.seq,
        progress: local.progress,
        thinking: isRunActive(snapshot.status) ? local.thinking : undefined,
      });
    }
    this.sync();
  }

  // Applies a pause/stop response. A control that the server queued behind
  // Gemini's current call (control_pending) keeps its flag until the run
  // really pauses or ends; one that already took effect clears it now.
  private adoptControl(snapshot: RunSnapshot) {
    this.merge(snapshot);
    this.settleControls(snapshot);
  }

  // 停止/暫停 feedback lasts until the run has stopped or paused.
  private settleControls(run: RunSnapshot | null) {
    const active = !!run && isRunActive(run.status);
    const stopping = this.state.stopping && active;
    const pausing = this.state.pausing && active && run?.status !== 'paused';
    if (stopping !== this.state.stopping || pausing !== this.state.pausing)
      this.commit({ stopping, pausing });
  }

  private setLivePointer(conversationId: string | null) {
    if (this.livePointer === conversationId) return;
    this.livePointer = conversationId;
    writeStorage('session', LIVE_CONVERSATION_KEY, conversationId);
  }

  private setOffline(offline: boolean) {
    publishSignals({ offline });
  }

  private switchConversation(conversationId: string) {
    this.stopActivity();
    this.commit({
      conversationId,
      runs: [],
      loading: true,
      stopping: false,
      pausing: false,
      error: '',
    });
    if (this.attached) void this.load();
  }

  private stopActivity() {
    this.loadToken += 1;
    this.loadController?.abort();
    this.loadController = null;
    this.poll?.controller.abort();
    this.poll = null;
    this.execution?.controller.abort('cancel');
    this.queued.clear();
    this.dropHandoff();
    this.releaseLease();
    this.transientToken += 1;
    this.transientShowing = false;
    this.endedRunId = null;
    clearTimeout(this.releaseTimer);
    clearTimeout(this.clickTimer);
    this.clearOverlays();
  }

  private clearTimers() {
    clearTimeout(this.releaseTimer);
    clearTimeout(this.clickTimer);
    clearTimeout(this.changesTimer);
    clearTimeout(this.finishedTimer);
  }

  private clearOverlays() {
    const ui = useAgentUi.getState();
    if (ui.activeRun) ui.setActiveRun(null);
    if (ui.spotlight) ui.setSpotlight(null);
    if (ui.cursor.visible || ui.cursor.clicking || ui.cursor.label)
      ui.setCursor({ visible: false, clicking: false, label: undefined });
    if (ui.executing) ui.setExecuting(null);
  }

  // Stop pointing at things right away (pause/stop pressed).
  private quietOverlays() {
    const ui = useAgentUi.getState();
    if (ui.cursor.visible)
      ui.setCursor({ visible: false, clicking: false, label: undefined });
    if (ui.spotlight?.mode === 'act') ui.setSpotlight(null);
  }

  // ---- executor lease ----------------------------------------------------

  // Every tab on the project follows the same conversation, but only one may
  // operate the run: client steps and handoff preparation run in the tab
  // holding the run's Web Lock (the first to ask, normally the one that
  // started it) until the run ends. Other tabs mirror the timeline, queue up
  // behind it, and take over when that tab closes or when you press 繼續 in
  // them (steal).
  private claimLease(runId: string, steal = false) {
    const current = this.lease;
    if (current?.runId === runId && (current.held || !steal)) return;
    this.releaseLease();
    const locks =
      typeof navigator === 'undefined' ? undefined : navigator.locks;
    if (!locks) {
      // Without Web Locks (old browsers, insecure origins) every tab
      // operates, as before.
      this.lease = { runId, held: true, release: () => undefined };
      return;
    }
    const queue = new AbortController();
    let unlock: () => void = () => undefined;
    const lease: Lease = {
      runId,
      held: false,
      release: () => {
        queue.abort();
        unlock();
      },
    };
    this.lease = lease;
    const hold = (waited: boolean) =>
      new Promise<void>((resolve) => {
        unlock = resolve;
        // A lease that was waited for may come with a stale local run (the
        // other tab may have just finished the step); read it again first.
        if (waited)
          void this.refresh(runId, new AbortController().signal).then(() =>
            this.takeLease(lease),
          );
        else this.takeLease(lease);
      });
    const lost = () => {
      unlock();
      if (this.lease !== lease) return;
      // Another tab took over (you pressed 繼續 there): stop operating here
      // and queue up behind it.
      this.lease = null;
      if (this.execution?.runId === runId)
        this.execution.controller.abort('lease');
      this.queued.clear();
      this.sync();
    };
    const name = LEASE_PREFIX + runId;
    if (steal) {
      void locks
        .request(name, { steal: true }, () =>
          this.lease === lease ? hold(false) : undefined,
        )
        .catch(lost);
      return;
    }
    void locks
      .request(name, { ifAvailable: true }, (lock) => {
        if (this.lease !== lease) return undefined;
        if (lock) return hold(false);
        // Another tab operates this run: mirror it and wait for the lock.
        publishSignals({ remote: true });
        void locks
          .request(name, { signal: queue.signal }, () =>
            this.lease === lease ? hold(true) : undefined,
          )
          .catch(lost);
        return undefined;
      })
      .catch(lost);
  }

  private takeLease(lease: Lease) {
    if (this.lease !== lease) return;
    lease.held = true;
    publishSignals({ remote: false });
    this.sync();
  }

  private releaseLease() {
    this.lease?.release();
    this.lease = null;
    publishSignals({ remote: false });
  }

  private holdsLease(runId: string) {
    return this.lease?.runId === runId && this.lease.held;
  }

  // ---- loading and polling ----------------------------------------------

  private async load() {
    const token = ++this.loadToken;
    this.loadController?.abort();
    const controller = new AbortController();
    this.loadController = controller;
    const conversationId = this.state.conversationId;
    if (!conversationId) return;
    for (let attempt = 0; ; attempt += 1) {
      try {
        let target = conversationId;
        let runs = await request<RunSnapshot[]>(
          `/agent/conversations/${conversationId}/runs`,
          'GET',
          undefined,
          controller.signal,
        );
        const latest = runs.length ? runs[runs.length - 1] : null;
        const live = readStorage('session', LIVE_CONVERSATION_KEY);
        if (
          !isRunActive(latest?.status) &&
          live &&
          live !== conversationId &&
          CONVERSATION_ID.test(live)
        ) {
          // This tab was following a run in another conversation (it started
          // before the project changed or the page reloaded): keep it.
          const other = await request<RunSnapshot[]>(
            `/agent/conversations/${live}/runs`,
            'GET',
            undefined,
            controller.signal,
          ).catch(() => [] as RunSnapshot[]);
          if (isRunActive(other[other.length - 1]?.status)) {
            runs = other;
            target = live;
          } else this.setLivePointer(null);
        }
        if (token !== this.loadToken) return;
        this.loadController = null;
        this.setOffline(false);
        const merged = mergeRuns(this.state.runs, runs, target);
        const last = merged.length ? merged[merged.length - 1] : null;
        // A stop or pause pressed before a reload may still be queued behind
        // Gemini's current call; sync() clears it once the run has obeyed.
        const queued = isRunActive(last?.status) ? last?.control_pending : null;
        this.commit({
          conversationId: target,
          runs: merged,
          loading: false,
          stopping: this.state.stopping || queued === 'cancel',
          pausing: this.state.pausing || queued === 'pause',
          // Keep errors from your own actions (e.g. a refused start) visible.
          error: this.state.error === OFFLINE_ERROR ? '' : this.state.error,
        });
        this.sync();
        return;
      } catch (error) {
        if (controller.signal.aborted || token !== this.loadToken) return;
        const status = statusOf(error);
        if (status >= 400 && status < 500) {
          this.commit({
            loading: false,
            error: errorText(error, '無法讀取先前的對話'),
          });
          return;
        }
        this.setOffline(attempt >= 1);
        // Show the problem instead of an endless placeholder; the history
        // still appears once the service answers.
        if (attempt === 2)
          this.commit({
            loading: false,
            error: this.state.error || OFFLINE_ERROR,
          });
        try {
          await wait(backoff(attempt), controller.signal);
        } catch {
          return;
        }
      }
    }
  }

  private ensurePolling(runId: string) {
    if (this.poll?.runId === runId) return;
    this.poll?.controller.abort();
    const poll = { runId, controller: new AbortController() };
    this.poll = poll;
    void this.pollEvents(runId, poll.controller.signal).finally(() => {
      if (this.poll === poll) this.poll = null;
    });
  }

  private async pollEvents(runId: string, signal: AbortSignal) {
    let attempt = 0;
    while (!signal.aborted && this.attached) {
      const run = this.find(runId);
      if (!run) return;
      try {
        const response = await request<RunEventsResponse>(
          `/agent/runs/${runId}/events?after=${run.seq}&wait=${POLL_WAIT_S}`,
          'GET',
          undefined,
          signal,
        );
        if (signal.aborted) return;
        attempt = 0;
        this.setOffline(false);
        if (response.events.length) this.applyEvents(runId, response.events);
        const current = this.find(runId);
        if (!current) return;
        if (!isRunActive(response.status) && current.seq >= response.seq) {
          // Finished and fully read; repair a local status that missed it.
          if (isRunActive(current.status)) await this.refresh(runId, signal);
          return;
        }
      } catch (error) {
        if (signal.aborted) return;
        if (statusOf(error) === 404) {
          this.lose(runId);
          return;
        }
        this.setOffline(attempt >= 1);
        try {
          await wait(backoff(attempt), signal);
        } catch {
          return;
        }
        attempt += 1;
      }
    }
  }

  private async refresh(runId: string, signal: AbortSignal) {
    try {
      const snapshot = await request<RunSnapshot>(
        `/agent/runs/${runId}`,
        'GET',
        undefined,
        signal,
      );
      const local = this.find(runId);
      if (!local) return;
      this.merged.delete(runId);
      this.replace({ ...snapshot, progress: local.progress });
      this.sync();
    } catch {
      // The next poll or reload repairs it.
    }
  }

  private lose(runId: string) {
    const run = this.find(runId);
    if (!run || !isRunActive(run.status)) return;
    this.replace({
      ...run,
      status: 'interrupted',
      pending: null,
      thinking: undefined,
      error: '找不到這次任務，可能已被清除',
    });
    this.sync();
  }

  private applyEvents(runId: string, events: RunEvent[]) {
    const before = this.find(runId);
    if (!before) return;
    let run = before;
    let flash: RunStep | null = null;
    let work: AgentWork | null = null;
    const now = Date.now() / 1000;
    for (const event of events) {
      const next = reduceRun(run, event);
      if (next === run) continue;
      run = next;
      if (
        event.type === 'step' &&
        event.data.executor === 'server' &&
        event.data.status === 'done' &&
        now - event.at < FRESH_EVENT_S
      ) {
        if (event.data.anchor) flash = event.data;
        work = followedWork(event.data) ?? work;
      }
    }
    if (run === before) return;
    const ahead = this.merged.get(runId) ?? 0;
    if (run.seq < ahead) {
      // Still replaying events that a merged snapshot already showed: move
      // the cursor and keep live-only facts without stepping the view back.
      this.replace({
        ...before,
        seq: run.seq,
        thinking: run.thinking,
        progress: run.progress,
      });
      this.sync();
      if (work) this.followWork(runId, work);
      return;
    }
    this.merged.delete(runId);
    this.replace(run);
    this.sync();
    if (flash) this.flashStep(flash);
    if (work) this.followWork(runId, work);
  }

  // Only the tab operating the run follows its work, while the run goes on
  // (not paused or being stopped) on the project open here.
  private canFollow(runId: string) {
    const run = this.latest();
    return (
      this.attached &&
      run?.id === runId &&
      isRunActive(run.status) &&
      run.status !== 'paused' &&
      !this.state.stopping &&
      !this.state.pausing &&
      !this.pauseRequest &&
      this.holdsLease(runId) &&
      !!run.project_id &&
      run.project_id === this.projectId
    );
  }

  // A job Gemini just started on the server: the page shows it as if you had
  // started it (lib/page-agent followJob). Queued behind client steps, so it
  // never races a command over the same page state; a pause or stop on the
  // way stops it.
  private followWork(runId: string, work: AgentWork) {
    if (!this.canFollow(runId)) return;
    const following = () => this.canFollow(runId);
    this.chain = this.chain
      .then(() => (following() ? followAgentWork(work, following) : undefined))
      .catch(() => undefined);
  }

  // ---- side effects driven by the run state ------------------------------

  private sync() {
    if (!this.attached) return;
    const run = this.latest();
    const active = run && isRunActive(run.status) ? run : null;
    const ui = useAgentUi.getState();
    if (ui.activeRun !== active) ui.setActiveRun(active);
    this.settleControls(active);
    if (!active) {
      if (run && this.endedRunId !== run.id) this.ended(run);
      return;
    }
    this.liveRuns.add(active.id);
    this.setLivePointer(active.conversation_id);
    clearTimeout(this.changesTimer);
    this.ensurePolling(active.id);
    this.claimLease(active.id);
    const pending = active.pending;
    const execution = this.execution;
    if (execution?.runId === active.id) {
      if (pending?.kind !== 'client' || pending.step_id !== execution.stepId)
        // Another tab (or a reload) already resolved this step.
        execution.controller.abort('cancel');
      else if (active.status === 'paused' && active.pause?.reason === 'user')
        // Paused from elsewhere, or the pause overtook the command.
        execution.controller.abort('pause');
    }
    if (
      active.status === 'awaiting_client' &&
      pending?.kind === 'client' &&
      this.holdsLease(active.id)
    )
      this.enqueue(active.id, pending);
    else this.queued.clear();
    if (pending?.kind === 'handoff') this.watchHandoff(active, pending);
    else this.dropHandoff();
    const driving =
      active.status === 'running' || active.status === 'awaiting_client';
    if (!driving && !this.execution && !this.preroll) {
      if (ui.cursor.visible)
        ui.setCursor({ visible: false, clicking: false, label: undefined });
      if (ui.spotlight?.mode === 'act')
        ui.setSpotlight(this.handoffSpotlight());
    }
  }

  private ended(run: RunSnapshot) {
    this.endedRunId = run.id;
    this.queued.clear();
    this.dropHandoff();
    this.releaseLease();
    this.execution?.controller.abort('cancel');
    this.transientToken += 1;
    this.transientShowing = false;
    clearTimeout(this.releaseTimer);
    this.clearOverlays();
    if (this.livePointer === run.conversation_id) this.setLivePointer(null);
    if (!this.liveRuns.has(run.id)) return;
    // Shown once: reopening this conversation later (another project and
    // back) must not replay the end of a run you already saw.
    this.liveRuns.delete(run.id);
    clearStepRecords(run.id);
    // Diff badges stay a moment so you can see what changed, then fade.
    clearTimeout(this.changesTimer);
    this.changesTimer = setTimeout(
      () => useAgentUi.getState().clearChanges(),
      CHANGES_LINGER_MS,
    );
    publishSignals({ finished: run });
    clearTimeout(this.finishedTimer);
    this.finishedTimer = setTimeout(
      () => publishSignals({ finished: null }),
      FINISHED_FLASH_MS,
    );
  }

  // A finished server step that touched something on screen gets a short
  // highlight, so even back-end work is visible where it lands.
  private flashStep(step: RunStep) {
    if (this.execution || this.handoff || !step.anchor) return;
    const ui = useAgentUi.getState();
    if (ui.spotlight || !visibleAgentAnchor(step.anchor)) return;
    ui.setSpotlight({
      anchor: step.anchor,
      mode: 'act',
      label: step.describe,
      stepId: step.id,
    });
    this.scheduleRelease(step.id);
  }

  // ---- client commands -------------------------------------------------

  private enqueue(runId: string, pending: ClientPending) {
    const key = `${runId}:${pending.step_id}`;
    if (this.queued.has(key)) return;
    this.queued.add(key);
    this.chain = this.chain
      .then(() => this.executeClient(runId, pending))
      .catch(() => undefined);
  }

  private awaiting(runId: string, stepId: string) {
    const run = this.latest();
    return (
      !!run &&
      run.id === runId &&
      run.status === 'awaiting_client' &&
      run.pending?.kind === 'client' &&
      run.pending.step_id === stepId
    );
  }

  private stillPending(runId: string, stepId: string, kind: string) {
    const run = this.latest();
    return (
      !!run &&
      run.id === runId &&
      isRunActive(run.status) &&
      run.pending?.kind === kind &&
      run.pending.step_id === stepId
    );
  }

  private async executeClient(runId: string, pending: ClientPending) {
    const stepId = pending.step_id;
    if (!this.attached || !this.awaiting(runId, stepId)) return;
    // A pause you just pressed may not have reached this tab yet (the
    // command was already on its way); let it land first.
    if (this.pauseRequest) {
      await this.pauseRequest;
      if (!this.awaiting(runId, stepId)) return;
    }
    // You pressed 停止 (the server applies it right after this command was
    // issued), or another tab operates this run. sync() queues the step
    // again if it is still waiting once that changes.
    if (this.state.stopping || !this.holdsLease(runId)) {
      this.queued.delete(`${runId}:${stepId}`);
      return;
    }
    // A reload since this tab ran the run's earlier steps lost the unsaved
    // draft with their edits: the next report says so (until delivered, see
    // postClientResult), and only a read runs before Gemini has seen the
    // screen again. That read runs afresh: an earlier result of it describes
    // the page before the reload.
    const reloaded = reloadedRun(runId);
    if (!reloaded) markRunLoad(runId);
    const fresh = reloaded && pending.name === 'ui.read_view';
    const record = fresh ? null : readStepRecord(runId, stepId);
    if (record?.kind === 'client') {
      // Already executed (the result POST was lost): report, never re-run.
      await this.postClientResult(
        runId,
        reloaded ? { ...record.body, reloaded } : record.body,
      );
      return;
    }
    const interrupted = record?.kind === 'started';
    if (interrupted || (reloaded && !fresh)) {
      const body = failedBody(
        stepId,
        interrupted ? INTERRUPTED_STEP_ERROR : RELOADED_STEP_ERROR,
      );
      if (reloaded) body.reloaded = true;
      writeStepRecord(runId, stepId, { kind: 'client', body });
      await this.postClientResult(runId, body);
      return;
    }
    // The run's refs were resolved against its own project; never apply
    // them to another project's drafts.
    if (
      !PROJECT_FREE_COMMANDS.has(pending.name) &&
      this.foreignProject(pending.project_id)
    ) {
      await this.postClientResult(
        runId,
        failedBody(stepId, PROJECT_MISMATCH_ERROR),
      );
      return;
    }
    writeStepRecord(runId, stepId, { kind: 'started' });
    const controller = new AbortController();
    const execution: Execution = {
      runId,
      stepId,
      controller,
      started: false,
    };
    this.execution = execution;
    clearTimeout(this.releaseTimer);
    useAgentUi.getState().setExecuting({ stepId, anchor: pending.anchor });
    let result: AgentCommandResult;
    try {
      result = await this.runCommand(pending, execution);
    } catch (error) {
      result = {
        ok: false,
        error: controller.signal.aborted
          ? PAUSED_STEP_ERROR
          : `畫面操作失敗：${errorText(error, '未知錯誤')}`,
      };
    } finally {
      if (this.execution === execution) this.execution = null;
      const ui = useAgentUi.getState();
      if (ui.executing?.stepId === stepId) ui.setExecuting(null);
    }
    const reason: unknown = controller.signal.reason;
    // Unmounting keeps the "started" mark: the step is reported as
    // interrupted after the page comes back.
    if (reason === 'detach') return;
    if (reason === 'cancel') return;
    if (reason === 'lease') {
      // The tab that took over runs it; nothing ran here unless the handler
      // had already started.
      if (!execution.started)
        writeStorage('session', stepKey(runId, stepId), null);
      return;
    }
    const body = clientBody(stepId, result);
    if (reloaded) body.reloaded = true;
    writeStepRecord(runId, stepId, { kind: 'client', body });
    if (this.pauseRequest) await this.pauseRequest;
    this.scheduleRelease(
      stepId,
      pending.name === 'ui.focus' ? 0 : PACE.release,
    );
    await this.postClientResult(runId, body);
  }

  // The run belongs to a project other than the one open on this page.
  private foreignProject(projectId: string | null | undefined) {
    return !!projectId && projectId !== this.projectId;
  }

  private async runCommand(
    pending: ClientPending,
    execution: Execution,
  ): Promise<AgentCommandResult> {
    const signal = execution.controller.signal;
    await waitForVisible(signal);
    if (pending.name === 'ui.focus') return this.focusCommand(pending, signal);
    let handler = getAgentCommand(pending.name);
    if (useAgentUi.getState().follow || !handler) {
      let refusal: string | undefined;
      try {
        refusal = await navigateAgent(pending.page);
      } catch {
        // A missing workbench is reported below.
      }
      // Your open node dialog keeps the page where it is: nothing ran.
      if (refusal) return { ok: false, error: refusal };
      throwIfAborted(signal);
      handler = await waitForAgentCommand(pending.name);
      throwIfAborted(signal);
    }
    if (!handler)
      return {
        ok: false,
        error: `目前畫面無法執行「${pending.describe}」，對應的工作區還沒有開啟`,
      };
    const run = handler;
    const ctx = this.commandContext(pending, signal);
    await ctx.focus(pending.anchor, pending.describe);
    if (pending.anchor) this.pulseClick();
    throwIfAborted(signal);
    execution.started = true;
    const result = normalizeResult(
      await settleCommand(
        Promise.resolve().then(() => run(pending.args ?? {}, ctx)),
        signal,
        (pending.timeout ?? CLIENT_TIMEOUT_S) * 1000 - COMMAND_MARGIN_MS,
      ),
    );
    // Paused while the handler ran, yet it finished within the grace: a
    // change that happened is reported as done but interrupted.
    if (signal.aborted)
      return result.ok
        ? { ...result, data: { ...result.data, interrupted: true } }
        : { ok: false, error: PAUSED_STEP_ERROR };
    try {
      // Point at the outcome (e.g. the new node) only when it is on screen;
      // the step itself already succeeded either way.
      if (
        result.ok &&
        result.anchor &&
        result.anchor !== pending.anchor &&
        (await waitForAnchor(result.anchor, 400, signal))
      )
        await ctx.focus(result.anchor, result.summary || pending.describe);
      await ctx.settle();
    } catch {
      // Paused while showing the outcome; the result itself still stands.
    }
    return result;
  }

  private commandContext(
    pending: ClientPending,
    signal: AbortSignal,
  ): AgentCommandContext {
    return {
      stepId: pending.step_id,
      describe: pending.describe,
      signal,
      focus: async (anchor, label) => {
        await this.point(
          anchor,
          {
            anchor: anchor ?? '',
            mode: 'act',
            label: label ?? pending.describe,
            stepId: pending.step_id,
          },
          { signal },
        );
      },
      markChange: (change) => useAgentUi.getState().markChange(change),
      settle: (ms = PACE.settle) =>
        wait(prefersReducedMotion() ? Math.min(ms, 40) : ms, signal),
    };
  }

  // Built-in ui.focus: point at an element and explain it, nothing else.
  private async focusCommand(
    pending: ClientPending,
    signal: AbortSignal,
  ): Promise<AgentCommandResult> {
    const args = pending.args ?? {};
    const anchor =
      typeof args.anchor === 'string' && args.anchor
        ? args.anchor
        : pending.anchor;
    const message =
      typeof args.message === 'string' && args.message.trim()
        ? args.message.trim()
        : pending.describe;
    const shown = await this.point(
      anchor,
      {
        anchor: anchor ?? '',
        mode: 'show',
        label: message,
        stepId: pending.step_id,
      },
      { signal, navigate: useAgentUi.getState().follow },
    );
    await wait(PACE.show, signal);
    return shown
      ? { ok: true, summary: '已在畫面上標示位置' }
      : {
          ok: true,
          summary: '目前畫面看不到這個位置，已改用文字提示',
          data: { visible: false },
        };
  }

  // Moves the ghost cursor to an anchor and locks the spotlight on it.
  // Resolves true when the element is on screen; a missing anchor still gets
  // the spotlight, which the overlay turns into a centered note.
  private async point(
    anchor: string | null,
    spotlight: AgentSpotlight,
    options: PointOptions = {},
  ) {
    const { signal } = options;
    const ui = useAgentUi.getState();
    if (!anchor) {
      if (ui.cursor.visible) ui.setCursor({ label: spotlight.label });
      return false;
    }
    const reduced = prefersReducedMotion();
    let element =
      visibleAgentAnchor(anchor) ??
      (ui.follow || options.navigate
        ? await waitForAnchor(anchor, ANCHOR_WAIT_MS, signal)
        : null);
    if (!element && options.navigate) {
      const page = pageForAnchor(anchor);
      if (page) {
        await navigateAgent(page).catch(() => undefined);
        element = await waitForAnchor(anchor, 1200, signal);
      }
    }
    throwIfAborted(signal);
    if (element && revealAgentElement(element, reduced))
      await waitForStable(element, signal);
    // Cut off where scrolling cannot reach (a canvas node panned out of its
    // pane) counts as missing: never point at whatever covers it.
    const seen = element
      ? agentVisibility(element, agentAnchorFrame(element))
      : null;
    if (!seen?.box) {
      // Nothing to point at: the overlay explains the step in a note and the
      // parked cursor drops its previous label.
      if (useAgentUi.getState().cursor.label)
        ui.setCursor({ label: undefined });
      ui.setSpotlight(spotlight);
      await wait(reduced ? 0 : PACE.lock, signal);
      return false;
    }
    // Release the previous target before travelling to the next one.
    const current = useAgentUi.getState().spotlight;
    if (current && current.anchor !== anchor) {
      const base = this.handoffSpotlight();
      if (!sameSpotlight(current, base)) ui.setSpotlight(base);
    }
    const target = agentHotspot(seen.box);
    if (!useAgentUi.getState().cursor.visible) {
      ui.setCursor({
        ...cursorOrigin(),
        visible: true,
        clicking: false,
        label: spotlight.label,
      });
      // Let the overlay place the cursor before it starts travelling.
      await wait(48, signal);
    }
    ui.setCursor({ ...target, visible: true, label: spotlight.label });
    await wait(reduced ? 0 : PACE.travel, signal);
    ui.setSpotlight(spotlight);
    await wait(reduced ? 0 : PACE.lock, signal);
    return true;
  }

  private pulseClick() {
    const ui = useAgentUi.getState();
    if (!ui.cursor.visible || prefersReducedMotion()) return;
    ui.setCursor({ clicking: true });
    clearTimeout(this.clickTimer);
    this.clickTimer = setTimeout(
      () => useAgentUi.getState().setCursor({ clicking: false }),
      PACE.click,
    );
  }

  private scheduleRelease(stepId: string, delay: number = PACE.release) {
    clearTimeout(this.releaseTimer);
    this.releaseTimer = setTimeout(() => {
      const ui = useAgentUi.getState();
      const current = ui.spotlight;
      if (current?.stepId === stepId && current.mode !== 'handoff')
        ui.setSpotlight(this.handoffSpotlight());
      if (ui.cursor.label) ui.setCursor({ label: undefined });
    }, delay);
  }

  private async postClientResult(runId: string, body: ClientResultBody) {
    let payload = body;
    for (
      let attempt = 0;
      this.attached && this.stillPending(runId, body.step_id, 'client');
      attempt += 1
    ) {
      try {
        this.merge(
          await request<RunSnapshot>(
            `/agent/runs/${runId}/client-result`,
            'POST',
            payload,
          ),
        );
        this.setOffline(false);
        break;
      } catch (error) {
        const status = statusOf(error);
        if (status === 404 || (status === 409 && !isBusy(error))) break;
        if (status === 422 && Object.keys(payload.data).length) {
          payload = { ...payload, data: {} };
          continue;
        }
        if (status >= 400 && status < 500 && status !== 409) return;
        this.setOffline(status === 0 && attempt >= 1);
        await wait(backoff(attempt)).catch(() => undefined);
      }
    }
    // Delivered, or the server moved on: the reload is reported only once.
    if (body.reloaded && this.attached) markRunLoad(runId);
  }

  // ---- handoffs ----------------------------------------------------------

  private watchHandoff(run: RunSnapshot, pending: HandoffPending) {
    const key = `${run.id}:${pending.step_id}`;
    let watch = this.handoff;
    if (watch?.key !== key) {
      this.dropHandoff();
      const created: HandoffWatch = {
        key,
        runId: run.id,
        stepId: pending.step_id,
        target: pending.target,
        projectId: pending.project_id ?? null,
        requested: pending.anchor,
        anchor: pending.anchor,
        message: pending.message,
        prefill: pending.prefill ?? {},
        phase: 'idle',
        resolved: false,
        stepDone: false,
        abort: new AbortController(),
        unsubscribe: () => undefined,
      };
      created.unsubscribe = subscribeAgentHandoff((target, data) =>
        this.noticeHandoff(created, target, data),
      );
      this.handoff = created;
      watch = created;
      const record = readStepRecord(run.id, pending.step_id);
      if (record?.kind === 'handoff') {
        // You finished or skipped it before the page reloaded: report again.
        void this.postHandoff(created, record.body).catch(() => undefined);
        return;
      }
    }
    if (watch.resolved) return;
    // Only the tab operating the run prepares the page; others point at the
    // button when you press 前往 there.
    if (
      run.status === 'awaiting_user' &&
      watch.phase === 'idle' &&
      this.holdsLease(run.id)
    )
      void this.prepare(watch);
    else {
      this.paintHandoff();
      this.revealNextStep(watch);
    }
  }

  // A workbench reported an action you completed in this tab.
  private noticeHandoff(
    watch: HandoffWatch,
    target: HandoffTarget,
    data: Record<string, unknown>,
  ) {
    if (this.handoff !== watch || watch.resolved) return;
    if (target === watch.target) {
      // The same action on another project is not the one Gemini asked for.
      const project =
        typeof data.project_id === 'string' && data.project_id
          ? data.project_id
          : this.projectId;
      if (this.blockedHandoff(watch, project)) return;
      void this.resolveHandoff(watch, 'done', data).catch(() => undefined);
      return;
    }
    // You completed the step the spotlight showed on the way (switched the
    // mode tab, created a dataset): once the page has settled, point at the
    // real button. Unrelated actions leave the page alone; while J.A.R.V.I.S.
    // is paused or stopping this waits until 繼續.
    if (
      watch.anchor !== watch.requested &&
      HANDOFF_STEP_ANCHORS[watch.anchor] === target &&
      watch.phase === 'ready'
    )
      setTimeout(() => {
        watch.stepDone = true;
        this.revealNextStep(watch);
      }, 300);
  }

  private revealNextStep(watch: HandoffWatch) {
    if (!watch.stepDone || !this.handoffLive(watch)) return;
    watch.stepDone = false;
    void this.revealHandoff(watch, false);
  }

  // The handoff waits for you and J.A.R.V.I.S. is neither paused nor being
  // paused or stopped: only then may it move the page by itself (`ready`:
  // once its preparation is done).
  private handoffLive(watch: HandoffWatch, ready = true) {
    const run = this.latest();
    return (
      this.handoff === watch &&
      !watch.resolved &&
      (!ready || watch.phase === 'ready') &&
      run?.id === watch.runId &&
      run.status === 'awaiting_user' &&
      !this.state.pausing &&
      !this.state.stopping &&
      !this.pauseRequest
    );
  }

  // The handoff acts on the run's project, and another project is open.
  private blockedHandoff(watch: HandoffWatch, projectId = this.projectId) {
    return (
      !PROJECT_FREE_HANDOFFS.has(watch.target) &&
      !!watch.projectId &&
      watch.projectId !== projectId
    );
  }

  private async prepare(watch: HandoffWatch) {
    watch.phase = 'preparing';
    const { signal } = watch.abort;
    const epoch = this.projectEpoch;
    // Dropped or resolved meanwhile; when only the open project changed,
    // start over for the project now open.
    const stale = () => {
      if (this.handoff !== watch || watch.resolved) return true;
      if (epoch === this.projectEpoch) return false;
      watch.phase = 'idle';
      this.sync();
      return true;
    };
    try {
      await waitForVisible(signal);
      // A pause you just pressed lands first, as for client steps.
      if (this.pauseRequest) await this.pauseRequest;
    } catch {
      return;
    }
    if (stale()) return;
    const live = () => this.handoffLive(watch, false);
    if (!live()) {
      // Paused or stopping meanwhile (e.g. while this tab was hidden): the
      // page stays as it is, and 繼續 prepares the handoff again.
      watch.phase = 'idle';
      return;
    }
    if (this.blockedHandoff(watch)) {
      // Another project is open: explain instead of pointing at its buttons.
      watch.phase = 'ready';
      this.paintHandoff();
      return;
    }
    let anchor = watch.requested;
    try {
      anchor =
        (await prepareHandoff(watch.target, watch.prefill, live)) || anchor;
    } catch {
      // A failing preparer still leaves the default button to point at.
    }
    if (stale()) return;
    if (!live()) {
      // Paused or stopping while the page was prepared: the same.
      watch.phase = 'idle';
      return;
    }
    watch.anchor = anchor;
    watch.stepDone = false;
    if (this.latest()?.status === 'awaiting_user') {
      // Point at the button you need to press, then hand over the stage.
      this.preroll = watch;
      try {
        await this.point(anchor, this.handoffSpotlightOf(watch), { signal });
      } catch {
        // Cancelled, or nothing to undo; the spotlight below takes over.
      } finally {
        if (this.preroll === watch) this.preroll = null;
      }
    }
    if (
      this.handoff !== watch ||
      watch.resolved ||
      epoch !== this.projectEpoch
    ) {
      // Resolved, skipped or stopped while the pointer was on its way: take
      // down what the preroll painted after the cleanup ran.
      const ui = useAgentUi.getState();
      if (
        ui.spotlight?.mode === 'handoff' &&
        ui.spotlight.stepId === watch.stepId
      )
        ui.setSpotlight(null);
      if (!this.execution && ui.cursor.visible)
        ui.setCursor({ visible: false, clicking: false, label: undefined });
      stale();
      return;
    }
    watch.phase = 'ready';
    const ui = useAgentUi.getState();
    if (ui.cursor.visible)
      ui.setCursor({ visible: false, clicking: false, label: undefined });
    this.paintHandoff();
    void this.keepHandoffVisible(watch);
  }

  // Content can grow after the button was revealed (a notice, a result list)
  // and push it off screen. Bring it back only when the layout moved it; a
  // scroll of your own leaves its document position unchanged. Nothing moves
  // while J.A.R.V.I.S. is paused or stopping; it measures afresh afterwards.
  private async keepHandoffVisible(watch: HandoffWatch) {
    const { signal } = watch.abort;
    let last: number | null = null;
    // Ticks the dialog the handoff pointed at first has been closed; a save
    // in it reports its own step, so give that a moment to move on first.
    let closed = 0;
    while (this.handoff === watch && !watch.resolved) {
      try {
        await wait(800, signal);
      } catch {
        return;
      }
      if (!this.handoffLive(watch)) {
        last = null;
        closed = 0;
        continue;
      }
      if (document.visibilityState !== 'visible') continue;
      const apply = DIALOG_APPLY[watch.anchor];
      if (apply && visibleAgentAnchor(apply)) {
        watch.opener = watch.anchor;
        watch.anchor = apply;
        last = null;
        this.paintHandoff();
        continue;
      }
      if (watch.opener && !visibleAgentAnchor(watch.anchor)) {
        // You closed the dialog without applying: back to its button.
        watch.anchor = watch.opener;
        watch.opener = undefined;
        last = null;
        this.paintHandoff();
        continue;
      }
      const element = visibleAgentAnchor(watch.anchor);
      if (!element) {
        if (
          DIALOG_EXITS.has(watch.anchor) &&
          watch.anchor !== watch.requested &&
          ++closed >= 2
        ) {
          closed = 0;
          last = null;
          watch.stepDone = true;
          this.revealNextStep(watch);
        }
        continue;
      }
      closed = 0;
      // scrollY is the document scroller's offset (html/body), so only the
      // inner containers are added.
      let position = element.getBoundingClientRect().top + window.scrollY;
      for (
        let node = element.parentElement;
        node && node !== document.body && node !== document.documentElement;
        node = node.parentElement
      )
        position += node.scrollTop;
      if (last !== null && Math.abs(position - last) > 4)
        revealAgentElement(element);
      last = position;
    }
  }

  private handoffSpotlight(): AgentSpotlight | null {
    const watch = this.handoff;
    if (
      !watch ||
      watch.resolved ||
      watch.phase !== 'ready' ||
      this.latest()?.status !== 'awaiting_user'
    )
      return null;
    return this.handoffSpotlightOf(watch);
  }

  // A handoff for another project says why instead of pointing at a button.
  private handoffSpotlightOf(watch: HandoffWatch): AgentSpotlight {
    const blocked = this.blockedHandoff(watch);
    return {
      anchor: blocked ? '' : watch.anchor,
      mode: 'handoff',
      label: blocked ? HANDOFF_PROJECT_HINT : watch.message,
      stepId: watch.stepId,
      canSkip: true,
      blocked: blocked || undefined,
    };
  }

  private paintHandoff() {
    if (this.transientShowing || this.preroll) return;
    const ui = useAgentUi.getState();
    const next = this.handoffSpotlight();
    const current = ui.spotlight;
    if (!next && current?.mode !== 'handoff') return;
    if (!sameSpotlight(current, next)) ui.setSpotlight(next);
  }

  private dropHandoff() {
    const watch = this.handoff;
    if (!watch) return;
    this.handoff = null;
    // Stops a preparation or pointer preroll that is still running.
    watch.abort.abort('cancel');
    watch.unsubscribe();
    const ui = useAgentUi.getState();
    if (
      ui.spotlight?.mode === 'handoff' &&
      ui.spotlight.stepId === watch.stepId
    )
      ui.setSpotlight(null);
  }

  private async resolveHandoff(
    watch: HandoffWatch,
    outcome: 'done' | 'skipped',
    data: Record<string, unknown> = {},
  ) {
    if (watch.resolved) return;
    // You saved or skipped the draft as it is after a reload, without the
    // run's earlier unsaved edits (only the tab operating the run, as in
    // answer).
    const reloaded = this.holdsLease(watch.runId) && reloadedRun(watch.runId);
    const body: HandoffBody = {
      step_id: watch.stepId,
      outcome,
      data: outcome === 'done' ? handoffFacts(data) : {},
      ...(reloaded ? { reloaded } : {}),
    };
    writeStepRecord(watch.runId, watch.stepId, { kind: 'handoff', body });
    await this.postHandoff(watch, body);
  }

  // Reports your action. The callout goes away at once, and the watch stays
  // resolved once the server has the report or has moved on. A report that
  // keeps failing brings the callout back and rejects, so 略過 can say so.
  private async postHandoff(watch: HandoffWatch, body: HandoffBody) {
    watch.resolved = true;
    watch.abort.abort('cancel');
    const ui = useAgentUi.getState();
    if (
      ui.spotlight?.mode === 'handoff' &&
      ui.spotlight.stepId === watch.stepId
    )
      ui.setSpotlight(null);
    let failure: unknown = null;
    let serverErrors = 0;
    for (
      let attempt = 0;
      this.attached && this.stillPending(watch.runId, watch.stepId, 'handoff');
      attempt += 1
    ) {
      try {
        this.merge(
          await request<RunSnapshot>(
            `/agent/runs/${watch.runId}/handoff`,
            'POST',
            body,
          ),
        );
        this.setOffline(false);
        break;
      } catch (error) {
        const status = statusOf(error);
        // Resolved elsewhere or the run ended: the server has moved on.
        if (status === 404 || (status === 409 && !isBusy(error))) break;
        if (status >= 500) serverErrors += 1;
        if (
          (status >= 400 && status < 500 && status !== 409) ||
          serverErrors >= MAX_SERVER_ERRORS
        ) {
          failure = error;
          break;
        }
        this.setOffline(status === 0 && attempt >= 1);
        await wait(backoff(attempt)).catch(() => undefined);
      }
    }
    if (failure === null) {
      // Delivered, or the server moved on: the reload is reported only once.
      if (body.reloaded && this.attached) markRunLoad(watch.runId);
      return;
    }
    // Let you try again: forget the report and bring the callout back (a
    // preparation cut short by the report points at the last known button).
    writeStorage('session', stepKey(watch.runId, watch.stepId), null);
    if (this.handoff === watch) {
      watch.resolved = false;
      watch.abort = new AbortController();
      watch.phase = 'ready';
      this.paintHandoff();
    }
    const message = errorText(failure, '無法回報你完成的操作');
    this.commit({ error: message });
    throw new Error(message);
  }

  // 「前往」 on a handoff card (yours), or a step you completed on the way:
  // run the preparer again (page, section, prefill) and point at the button.
  private async revealHandoff(watch: HandoffWatch, yours = true) {
    if (!this.blockedHandoff(watch)) {
      // Your 前往 prepares the page even while paused; the rest only live.
      const live = yours ? undefined : () => this.handoffLive(watch);
      try {
        const anchor = await prepareHandoff(watch.target, watch.prefill, live);
        if (this.handoff !== watch || watch.resolved) return;
        watch.anchor = anchor || watch.requested;
      } catch {
        // Keep the previous anchor.
      }
      if (this.handoff !== watch || watch.resolved) return;
      // Paused or stopped while the page was prepared: point at nothing
      // now, and at the next button after 繼續.
      watch.stepDone = !!live && !live();
      if (watch.stepDone) return;
      const element = visibleAgentAnchor(watch.anchor);
      if (element) revealAgentElement(element);
    }
    watch.phase = 'ready';
    useAgentUi.getState().setSpotlight(this.handoffSpotlightOf(watch));
  }

  // 「定位」 on a timeline step: navigate if needed and show the element.
  private async highlight(anchor: string, label?: string) {
    const token = ++this.transientToken;
    let element = visibleAgentAnchor(anchor);
    if (!element) {
      const page = pageForAnchor(anchor);
      if (page) {
        await navigateAgent(page).catch(() => undefined);
        element = await waitForAnchor(anchor, 1500).catch(() => null);
      }
    }
    if (token !== this.transientToken || !this.attached || this.execution) {
      // Still the latest 定位: give up the flag an earlier, superseded call
      // set, or handoff callouts could never be repainted.
      if (token === this.transientToken) this.transientShowing = false;
      return;
    }
    if (element) revealAgentElement(element);
    this.transientShowing = true;
    useAgentUi.getState().setSpotlight({ anchor, mode: 'show', label });
    await wait(PACE.show + (element ? 0 : 800));
    if (token !== this.transientToken) return;
    this.transientShowing = false;
    const ui = useAgentUi.getState();
    if (ui.spotlight?.mode === 'show' && ui.spotlight.anchor === anchor)
      ui.setSpotlight(this.handoffSpotlight());
  }
}

// ---------------------------------------------------------------------------
// Hook

export function useAgentRun(projectId: string | null): AgentRunController {
  const [engine] = useState(() => new AgentRunEngine());
  const state = useSyncExternalStore(
    engine.subscribe,
    engine.getSnapshot,
    engine.getServerSnapshot,
  );
  useEffect(() => {
    engine.attach();
    return () => engine.detach();
  }, [engine]);
  useEffect(() => {
    engine.setProject(projectId);
  }, [engine, projectId]);
  return useMemo(
    () => ({
      conversationId: state.conversationId,
      runs: state.runs,
      run: state.runs.length ? state.runs[state.runs.length - 1] : null,
      starting: state.starting,
      loading: state.loading,
      stopping: state.stopping,
      pausing: state.pausing,
      error: state.error,
      start: engine.start,
      answer: engine.answer,
      skipHandoff: engine.skipHandoff,
      pause: engine.pause,
      resume: engine.resume,
      cancel: engine.cancel,
      reset: engine.reset,
      refocus: engine.refocus,
    }),
    [engine, state],
  );
}
