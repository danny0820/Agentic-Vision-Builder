// Browser command bus between Agent runs and the workbenches.
//
// Workbenches register the handlers that their own buttons already use, so an
// Agent client step runs the exact same code path as a user click. Handlers
// must only change unsaved drafts or the view (R0/R1); persistent actions are
// handed off: the bus spotlights the real button and the workbench reports the
// user's completed action with notifyAgentHandoff().

import {
  EMPTY_RUN_VIEW,
  type AgentPage,
  type HandoffTarget,
  type RunView,
} from '@/lib/agent-run';

export type AgentChange = {
  scope: 'flow' | 'pipeline';
  id: string;
  kind: 'added' | 'changed' | 'removed' | 'targeted';
  label?: string;
};

export type AgentCommandResult = {
  ok: boolean;
  summary?: string;
  // Compact facts for the model. Keys starting with `_` are UI-only and are
  // stripped by the server before the model sees them.
  data?: Record<string, unknown>;
  error?: string;
  // Element to highlight after the command ran (see resolveAgentAnchor).
  anchor?: string | null;
};

export type AgentCommandContext = {
  stepId: string;
  describe: string;
  signal: AbortSignal;
  // Moves the ghost cursor to an anchor and spotlights it; resolves when the
  // travel animation has finished (immediately with reduced motion).
  focus: (anchor: string | null, label?: string) => Promise<void>;
  // Records a node/box change so canvases can render diff badges and glow.
  markChange: (change: AgentChange) => void;
  // Short pause so each visible change can be followed by the user.
  settle: (ms?: number) => Promise<void>;
};

export type AgentCommandHandler = (
  args: Record<string, unknown>,
  ctx: AgentCommandContext,
) => Promise<AgentCommandResult> | AgentCommandResult;

const commands = new Map<
  string,
  { scope: string; handler: AgentCommandHandler }
>();
const commandListeners = new Set<() => void>();

export function registerAgentCommands(
  scope: string,
  handlers: Record<string, AgentCommandHandler>,
) {
  for (const [name, handler] of Object.entries(handlers))
    commands.set(name, { scope, handler });
  commandListeners.forEach((listener) => listener());
  return () => {
    for (const [name, entry] of commands)
      if (entry.scope === scope && handlers[name] === entry.handler)
        commands.delete(name);
  };
}

export function getAgentCommand(name: string) {
  return commands.get(name)?.handler;
}

// Lazily mounted workbenches register after navigation; wait for them.
export function waitForAgentCommand(name: string, timeoutMs = 4000) {
  const existing = getAgentCommand(name);
  if (existing) return Promise.resolve(existing);
  return new Promise<AgentCommandHandler | undefined>((resolve) => {
    const done = (value: AgentCommandHandler | undefined) => {
      commandListeners.delete(check);
      clearTimeout(timer);
      resolve(value);
    };
    const check = () => {
      const handler = getAgentCommand(name);
      if (handler) done(handler);
    };
    const timer = setTimeout(() => done(undefined), timeoutMs);
    commandListeners.add(check);
  });
}

// ---------------------------------------------------------------------------
// Navigation

// Resolves with the reason when the page refuses to leave (your open node
// dialog would stay over the other page); nothing changed then.
type Navigator = (
  page: AgentPage,
) => Promise<string | undefined | void> | string | undefined | void;
let navigator: Navigator | null = null;

export function registerAgentNavigator(fn: Navigator) {
  navigator = fn;
  return () => {
    if (navigator === fn) navigator = null;
  };
}

export async function navigateAgent(page: AgentPage) {
  if (page === 'any' || !navigator) return undefined;
  return (await navigator(page)) || undefined;
}

// ---------------------------------------------------------------------------
// View facts sent when a run starts

type ViewProvider = () => Partial<RunView>;
const viewProviders = new Map<string, ViewProvider>();

export function registerAgentViewProvider(scope: string, fn: ViewProvider) {
  viewProviders.set(scope, fn);
  return () => {
    if (viewProviders.get(scope) === fn) viewProviders.delete(scope);
  };
}

export function collectAgentView(): RunView {
  let view: RunView = { ...EMPTY_RUN_VIEW };
  // The page provider is applied first; workbench providers add their facts.
  const ordered = [...viewProviders.entries()].sort(([a], [b]) =>
    a === 'page' ? -1 : b === 'page' ? 1 : a.localeCompare(b),
  );
  for (const [, provider] of ordered) {
    try {
      view = { ...view, ...provider() };
    } catch {
      // A broken provider must not block the request.
    }
  }
  return view;
}

// ---------------------------------------------------------------------------
// Handoffs

export type HandoffSpec = {
  page: AgentPage;
  anchor: string;
  label: string;
};

// Canonical targets; backend/agent_tools/ui.py uses the same names/anchors.
export const HANDOFF_TARGETS: Record<HandoffTarget, HandoffSpec> = {
  'project.save': {
    page: 'flow.models',
    anchor: 'project.save',
    label: '儲存草稿',
  },
  'project.create': {
    page: 'any',
    anchor: 'project.create',
    label: '建立專案',
  },
  'flow.mode_train': {
    page: 'flow.models',
    anchor: 'flow.mode.train',
    label: '切換到訓練流程',
  },
  'flow.mode_inference': {
    page: 'flow.models',
    anchor: 'flow.mode.inference',
    label: '切換到檢測流程',
  },
  'training.start': {
    page: 'flow.models',
    anchor: 'training.start',
    label: '開始訓練',
  },
  'calibration.run': {
    page: 'flow.models',
    anchor: 'calibration.run',
    label: '執行校準',
  },
  'calibration.save': {
    page: 'flow.models',
    anchor: 'calibration.save',
    label: '保存校準設定',
  },
  'calibration.adjust': {
    page: 'flow.models',
    anchor: 'calibration.threshold',
    label: '調整判定門檻',
  },
  'version.publish': {
    page: 'flow.models',
    anchor: 'publish.save',
    label: '發布檢測版本',
  },
  'version.activate': {
    page: 'flow.models',
    anchor: 'flow.version-select',
    label: '選用檢測版本',
  },
  'images.upload': {
    page: 'flow.models',
    anchor: 'images.upload',
    label: '上傳圖片',
  },
  'flow.region': {
    page: 'flow.models',
    anchor: 'node-dialog.save',
    label: '框選檢查範圍',
  },
  'pipeline.configure': {
    page: 'flow.application',
    anchor: 'pipeline.node-dialog.open',
    label: '設定節點參數',
  },
  'pipeline.save': {
    page: 'flow.application',
    anchor: 'pipeline.save',
    label: '保存應用版本',
  },
  'realtime.start': {
    page: 'realtime',
    anchor: 'realtime.start',
    label: '開始即時檢測',
  },
  'label.save': { page: 'label', anchor: 'label.save', label: '保存標註' },
  'label.upload': {
    page: 'label',
    anchor: 'label.upload-images',
    label: '上傳標註圖片',
  },
  'label.create_dataset': {
    page: 'label',
    anchor: 'label.create-dataset',
    label: '建立標註資料集',
  },
  'custom_node.test': {
    page: 'flow.application',
    anchor: 'custom.test',
    label: '測試自訂節點',
  },
  'custom_node.save': {
    page: 'flow.application',
    anchor: 'custom.save',
    label: '保存自訂節點',
  },
};

// A preparer reveals the target (select a node, open a section, prefill a
// field) and may return a more specific anchor than the default one. It
// stops changing the page once `live` turns false (paused or stopped).
type HandoffPreparer = (
  prefill: Record<string, string>,
  live: () => boolean,
) => Promise<string | null | void> | string | null | void;
const preparers = new Map<HandoffTarget, HandoffPreparer>();

export function registerHandoffPreparer(
  target: HandoffTarget,
  fn: HandoffPreparer,
) {
  preparers.set(target, fn);
  return () => {
    if (preparers.get(target) === fn) preparers.delete(target);
  };
}

export async function prepareHandoff(
  target: HandoffTarget,
  prefill: Record<string, string> = {},
  live: () => boolean = () => true,
) {
  const spec = HANDOFF_TARGETS[target];
  // Your open node dialog keeps the page where it is: nothing is prepared.
  if (await navigateAgent(spec.page)) return spec.anchor;
  let preparer = preparers.get(target);
  for (let i = 0; !preparer && i < 20; i += 1) {
    await new Promise((resolve) => setTimeout(resolve, 100));
    preparer = preparers.get(target);
  }
  if (!live()) return spec.anchor;
  const anchor = preparer ? await preparer(prefill, live) : null;
  return anchor || spec.anchor;
}

type HandoffListener = (
  target: HandoffTarget,
  data: Record<string, unknown>,
) => void;
const handoffListeners = new Set<HandoffListener>();

// Call after the USER completed a persistent action (save succeeded, training
// job created, ...). Include ids such as job_id / pipeline_id / project_id.
export function notifyAgentHandoff(
  target: HandoffTarget,
  data: Record<string, unknown> = {},
) {
  handoffListeners.forEach((listener) => listener(target, data));
}

export function subscribeAgentHandoff(listener: HandoffListener) {
  handoffListeners.add(listener);
  return () => {
    handoffListeners.delete(listener);
  };
}

// ---------------------------------------------------------------------------
// Work the Agent started

// A job or video test a server step started (its step.ui.follow). It is not a
// command: the run hook hands it to the page, which shows it like work you
// started.
export type AgentWork = { kind: 'job' | 'session'; id: string };

// `following` turns false once the run pauses or stops; the page stops
// changing for it then.
type WorkFollower = (
  work: AgentWork,
  following: () => boolean,
) => Promise<void> | void;
let workFollower: WorkFollower | null = null;

export function registerWorkFollower(fn: WorkFollower) {
  workFollower = fn;
  return () => {
    if (workFollower === fn) workFollower = null;
  };
}

// Never rejects: following is only for you to watch, the run goes on anyway.
export async function followAgentWork(
  work: AgentWork,
  following: () => boolean = () => true,
) {
  try {
    await workFollower?.(work, following);
  } catch {
    // The work stays reachable from 工作與結果.
  }
}

// ---------------------------------------------------------------------------
// Anchors

// Anchor forms:
//   'node:<id>'   model-flow canvas node   (.lifecycle-flow-surface)
//   'pnode:<id>'  application canvas node  (.cf-canvas)
//   'label.box:<index>' a label box row
//   anything else: [data-agent-anchor="<anchor>"]
export function resolveAgentAnchor(anchor: string | null | undefined) {
  if (!anchor || typeof document === 'undefined') return null;
  const escape = (value: string) =>
    typeof CSS !== 'undefined' && CSS.escape ? CSS.escape(value) : value;
  let element: Element | null = null;
  if (anchor.startsWith('node:'))
    element = document.querySelector(
      `.lifecycle-flow-surface .react-flow__node[data-id="${escape(anchor.slice(5))}"]`,
    );
  else if (anchor.startsWith('pnode:'))
    element = document.querySelector(
      `.cf-canvas .react-flow__node[data-id="${escape(anchor.slice(6))}"]`,
    );
  else {
    const matches = document.querySelectorAll(
      `[data-agent-anchor="${escape(anchor)}"]`,
    );
    // Prefer a rendered match; hidden workbenches stay mounted. Fixed
    // elements have no offsetParent, so check for layout boxes instead.
    element =
      [...matches].find((item) => item.getClientRects().length > 0) ??
      matches[0] ??
      null;
  }
  return element instanceof HTMLElement ? element : null;
}
