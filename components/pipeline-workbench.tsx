'use client';

import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import {
  ReactFlow,
  ReactFlowProvider,
  Background,
  BaseEdge,
  Controls,
  Handle,
  Position,
  addEdge,
  applyNodeChanges,
  applyEdgeChanges,
  getSmoothStepPath,
  useReactFlow,
  useNodesInitialized,
  useStoreApi,
  type Connection,
  type Edge,
  type EdgeProps,
  type FitViewOptions,
  type NodeProps,
} from '@xyflow/react';
import {
  Bot,
  Code2,
  FilePlus,
  Pencil,
  Plus,
  Save,
  Sparkles,
  Trash2,
  Play,
  Undo2,
} from 'lucide-react';
import {
  api,
  type Project,
  type TrainingArtifact,
  type InspectionVersion,
} from '@/lib/inspection';
import {
  checkPipelineParams,
  compactPipelineValue,
  errorText,
  freePipelinePosition,
  isJsonObject,
  isPipelineKind,
  pipelineBounds,
  pipelineBuiltinSchemas,
  pipelineChainText,
  pipelineDescriptions,
  pipelineFieldHints,
  pipelineLabels,
  pipelineNodeProblem,
  pipelineNodeRef,
  pipelineNodeTitle,
  pipelineParamDiff,
  pipelineSingletonKinds,
  resolvePipelineNode,
  schemaDefaults,
  reconcileParams,
  upstreamClassifierId,
  upstreamDetectionRoi,
  validatePipeline,
  type CustomDefinition,
  type FramePayload,
  type JsonObject,
  type ParameterSchema,
  type Pipeline,
  type PipelineKind,
  type PipelineNode,
} from '@/lib/custom-flow';
import {
  notifyAgentHandoff,
  registerAgentCommands,
  registerAgentViewProvider,
  registerHandoffPreparer,
  resolveAgentAnchor,
  type AgentChange,
  type AgentCommandContext,
  type AgentCommandHandler,
  type AgentCommandResult,
} from '@/lib/agent-bridge';
import { useAgentChange, useAgentUi } from '@/lib/agent-ui-store';
import StudioButton from '@/components/studio-button';
import { HelpTip } from '@/components/node-help';
import ResizableWorkspace, {
  PanelResizeHandle,
} from '@/components/resizable-workspace';
import CustomNodeEditor, {
  type CustomNodeDraftOutcome,
  type CustomNodeEditorHandle,
} from '@/components/custom-node-editor';
import ApplicationParameterFields, {
  type ParameterFlash,
} from '@/components/application-parameter-fields';
import ApplicationNodeOperationDialog from '@/components/application-node-operation-dialog';
import { applicationContext, type ApplicationDraft } from '@/lib/agent';

type PipelineWorkbenchProps = {
  project: Project;
  disabled?: boolean;
  active?: boolean;
  editPipelineRequest?: { projectId: string; id: string; nonce: number } | null;
  pipelineRevision?: number;
  onPipelinesChanged?: () => void;
};

type Busy = 'save' | 'preview' | 'load' | 'delete' | null;
type ChangeRecord = AgentChange & { at: number };

// 「復原 Agent 修改」: the draft before the Agent's first edit of a run, the
// draft it left behind (undo is offered while the canvas still matches it)
// and how many steps changed it.
type AgentUndo = {
  draft: ApplicationDraft;
  applied: string;
  runId: string | null;
  count: number;
};

// Canvas state for async Agent handlers. One persistent object: refreshed
// after every render and updated optimistically by each Agent edit, so a
// handler never reads a value that is older than its own last change.
type LiveCanvas = {
  project: Project;
  active: boolean;
  disabled: boolean;
  busy: Busy;
  nodes: PipelineNode[];
  edges: Edge[];
  name: string;
  dirty: boolean;
  loadedId: string;
  selectedId: string | null;
  definitions: CustomDefinition[];
  pipelines: Pipeline[];
  artifacts: TrainingArtifact[];
  versions: InspectionVersion[];
  showEditor: boolean;
  editorKey: number;
  editorAgentPrompt: string;
  editingDefinition: CustomDefinition | undefined;
  // You have 開啟節點操作 open (J.A.R.V.I.S. never opens it): its unapplied
  // edits live in the dialog, which unmounts when the selection changes.
  nodeDialog: boolean;
};

const PIPELINE_COMMANDS = [
  'pipeline.apply_recipe',
  'pipeline.add_node',
  'pipeline.remove_node',
  'pipeline.connect',
  'pipeline.disconnect',
  'pipeline.set_params',
  'pipeline.set_model',
  'pipeline.load',
  'pipeline.new',
  'pipeline.validate',
  'pipeline.select_node',
  'custom_node.draft',
] as const;
type PipelineCommand = (typeof PIPELINE_COMMANDS)[number];
type CommandArgs = Record<string, unknown>;
type CommandImpl = (
  args: CommandArgs,
  ctx: AgentCommandContext,
) => Promise<AgentCommandResult>;

type PipelineActions = {
  run: (
    name: PipelineCommand,
    args: CommandArgs,
    ctx: AgentCommandContext,
  ) => Promise<AgentCommandResult>;
  loadRequested: (id: string) => void;
  prepareSave: (prefill: Record<string, string>) => Promise<string>;
  prepareConfigure: (prefill: Record<string, string>) => Promise<string | null>;
  prepareCustom: (anchor: 'custom.test' | 'custom.save') => Promise<string>;
  view: () => Record<string, unknown> | null;
};

type ModelBinding = { versionId?: string; artifactId: string; name: string };

type AppliedPlan = {
  name: string;
  summary: string;
  nodes: PipelineNode[];
  edges: Edge[];
  projectId: string | null;
  ready: boolean;
  todos: string[];
  warnings: string[];
};

// Agent pacing: each visible change gets a beat the person can follow.
const REVEAL_STEP_MS = 190;
const REMOVE_FADE_MS = 420;
const CAMERA_MS = 380;
// custom_node.draft must answer within its 180 s tool timeout (175 s on the
// page); a longer generation is awaited by sending the same request again.
const DRAFT_WAIT_MS = 165000;
const NOT_READY: AgentCommandResult = {
  ok: false,
  error: '應用畫布尚未就緒，請稍候再試。',
};
const DIRTY_BLOCK =
  '應用畫布有未保存的修改，這個操作會覆蓋它們；請先交接「保存應用版本」（pipeline.save），保存後再操作。';
// Same wording as the model flow's node dialog.
const EDITING_DIALOG = '你正在編輯節點設定，請先套用或關閉視窗後再繼續。';
const INTERRUPTED = '步驟已中斷，應用畫布沒有修改。';
// Framing after content replaces the draft: Agent steps cap the zoom so a
// small graph stays readable; 復原 frames as before J.A.R.V.I.S.
const AGENT_FIT: FitViewOptions = { padding: 0.2, maxZoom: 1.2 };
const UNDO_FIT: FitViewOptions = { padding: 0.2 };
// The first node you add to an empty canvas is shown at natural size, so the
// palette's next nodes (a three-column grid beside it) still land on screen.
const FIRST_NODE_FIT: FitViewOptions = { maxZoom: 1 };
// A parameter highlight lasts as long as the node's diff badge.
const PARAM_FLASH_MS = 6000;
const AGENT_BADGES: Record<AgentChange['kind'], string> = {
  added: '新增',
  changed: '已修改',
  removed: '移除',
  targeted: '檢視',
};

const sleep = (ms: number) =>
  new Promise<void>((resolve) => setTimeout(resolve, ms));

const USAGE_KEYS = ['prompt', 'cached', 'output', 'thoughts'] as const;

// Tokens of the custom-node generator (a separate Gemini call) travel back in
// a UI-only key, so the run's meter and budget include them.
function generatorUsage(outcome: CustomNodeDraftOutcome): JsonObject {
  const usage = 'usage' in outcome ? outcome.usage : null;
  if (!isJsonObject(usage)) return {};
  const counts: JsonObject = {};
  for (const key of USAGE_KEYS) {
    const value = usage[key];
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0)
      counts[key] = Math.round(value);
  }
  return Object.values(counts).some((value) => value !== 0)
    ? { _usage: counts }
    : {};
}

// One animation frame, with a timer fallback for background tabs.
const nextFrame = () =>
  new Promise<void>((resolve) => {
    const timer = setTimeout(resolve, 60);
    requestAnimationFrame(() => {
      clearTimeout(timer);
      resolve();
    });
  });

function prefersReducedMotion() {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

// The ghost cursor only travels to elements the person can actually see.
function anchorVisible(anchor: string) {
  const element = resolveAgentAnchor(anchor);
  if (!element || element.offsetParent === null) return false;
  const rect = element.getBoundingClientRect();
  return rect.width > 0 && rect.height > 0;
}

function revealAnchor(anchor: string) {
  resolveAgentAnchor(anchor)?.scrollIntoView({
    block: 'nearest',
    behavior: prefersReducedMotion() ? 'auto' : 'smooth',
  });
}

async function waitUntil<T>(
  read: () => T | null | undefined,
  timeoutMs: number,
): Promise<T | null> {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const value = read();
    if (value) return value;
    if (Date.now() > deadline) return null;
    await nextFrame();
  }
}

// Resolves with the promise value, or 'timeout' / 'aborted' if those win.
function raceStep<T>(
  promise: Promise<T>,
  timeoutMs: number,
  signal: AbortSignal,
): Promise<T | 'timeout' | 'aborted'> {
  return new Promise((resolve) => {
    if (signal.aborted) {
      resolve('aborted');
      return;
    }
    // `finish` only runs asynchronously, after both bindings exist.
    const finish = (value: T | 'timeout' | 'aborted') => {
      clearTimeout(timer);
      signal.removeEventListener('abort', onAbort);
      resolve(value);
    };
    const onAbort = () => finish('aborted');
    const timer = setTimeout(() => finish('timeout'), timeoutMs);
    signal.addEventListener('abort', onAbort);
    promise.then(finish, () => finish('timeout'));
  });
}

const text = (value: unknown, limit = 200) =>
  typeof value === 'string' ? value.trim().slice(0, limit) : '';

const texts = (value: unknown) =>
  Array.isArray(value)
    ? value
        .filter(
          (item): item is string =>
            typeof item === 'string' && item.trim() !== '',
        )
        .map((item) => item.trim())
        .slice(0, 8)
    : [];

function dialogBlocked(state: LiveCanvas) {
  return state.nodeDialog ? EDITING_DIALOG : null;
}

function editBlocked(state: LiveCanvas) {
  if (state.disabled)
    return '目前有工作執行中，應用畫布暫時鎖定；等工作結束後再修改。';
  if (state.busy) return '應用畫布正在保存、載入或試跑，請稍候再試。';
  return dialogBlocked(state);
}

// Checked again right before a step changes the canvas or the selection:
// while the cursor travelled you may have paused the run or opened a node
// dialog.
function lateBlocked(
  state: LiveCanvas,
  ctx: AgentCommandContext,
  check: (state: LiveCanvas) => string | null = editBlocked,
) {
  return ctx.signal.aborted ? INTERRUPTED : check(state);
}

function graphFacts(state: LiveCanvas) {
  const issues = validatePipeline(state.nodes, state.edges);
  return {
    chain: pipelineChainText(state.nodes, state.edges),
    ...(issues.length ? { issues: issues.slice(0, 6) } : {}),
  };
}

function artifactName(artifact: TrainingArtifact) {
  return typeof artifact.metadata.name === 'string'
    ? artifact.metadata.name
    : `${artifact.method === 'classifier' ? '分類' : '偵測'}訓練模型`;
}

function modelLabel(state: LiveCanvas, data: PipelineNode['data']) {
  if (data.version_id)
    return (
      state.versions.find((item) => item.id === data.version_id)?.name ??
      '已保存版本'
    );
  if (data.artifact_id) {
    const artifact = state.artifacts.find(
      (item) => item.id === data.artifact_id,
    );
    return artifact ? artifactName(artifact) : '模型產物';
  }
  return null;
}

// Compact node facts for the model: refs, never raw ids.
function describeNode(state: LiveCanvas, node: PipelineNode) {
  const item: Record<string, unknown> = {
    ref: pipelineNodeRef(state.nodes, node),
    kind: node.data.kind,
  };
  if (node.data.label && node.data.label !== pipelineLabels[node.data.kind])
    item.label = node.data.label;
  if (node.data.kind === 'detector' || node.data.kind === 'classifier')
    item.model = modelLabel(state, node.data);
  return item;
}

function buildNode(
  kind: PipelineKind,
  custom: CustomDefinition | undefined,
  id: string,
  position: { x: number; y: number },
  patch: JsonObject = {},
  label = '',
): PipelineNode {
  const params = schemaDefaults(
    custom?.params_schema ?? { properties: pipelineBuiltinSchemas[kind] },
  );
  for (const [key, value] of Object.entries(patch)) {
    if (value === null) delete params[key];
    else params[key] = value;
  }
  // Each count line needs its own id so several lines can share one flow.
  if (typeof params.line_id === 'string' && !('line_id' in patch))
    params.line_id = `line-${id}`;
  return {
    id,
    type: 'pipeline',
    position,
    data: {
      kind,
      label: label || custom?.name || pipelineLabels[kind],
      params,
      ...(custom
        ? { definition_id: custom.id, definition_version: custom.version }
        : {}),
    },
  };
}

function bindModel(
  data: PipelineNode['data'],
  binding: ModelBinding,
): PipelineNode['data'] {
  if (!binding.versionId)
    return { ...data, version_id: undefined, artifact_id: binding.artifactId };
  // A published version brings its frozen thresholds, as in the inspector.
  const params = { ...data.params };
  delete params.confidence;
  delete params.iou;
  return {
    ...data,
    version_id: binding.versionId,
    artifact_id: binding.artifactId,
    params,
  };
}

// True when `to` is reachable from `from` by following edges downstream.
function reaches(edges: Edge[], from: string, to: string) {
  const seen = new Set<string>();
  let frontier = [from];
  while (frontier.length) {
    const next: string[] = [];
    for (const id of frontier) {
      if (id === to) return true;
      if (seen.has(id)) continue;
      seen.add(id);
      for (const edge of edges) if (edge.source === id) next.push(edge.target);
    }
    frontier = next;
  }
  return false;
}

// Small graphs are framed with some room so the camera never zooms in hard.
function framedBounds(bounds: {
  x: number;
  y: number;
  width: number;
  height: number;
}) {
  const width = Math.max(bounds.width, 760);
  const height = Math.max(bounds.height, 380);
  return {
    x: bounds.x - (width - bounds.width) / 2,
    y: bounds.y - (height - bounds.height) / 2,
    width,
    height,
  };
}

// Server plans are already validated; this only guards the shape.
function readPlan(raw: unknown): AppliedPlan | null {
  if (
    !isJsonObject(raw) ||
    !Array.isArray(raw.nodes) ||
    !Array.isArray(raw.edges)
  )
    return null;
  const nodes: PipelineNode[] = [];
  for (const [index, item] of raw.nodes.entries()) {
    if (!isJsonObject(item) || typeof item.id !== 'string' || !item.id)
      return null;
    const data = item.data;
    if (!isJsonObject(data) || !isPipelineKind(data.kind)) return null;
    const position = item.position;
    nodes.push({
      id: item.id,
      type: 'pipeline',
      selected: false,
      position:
        isJsonObject(position) &&
        typeof position.x === 'number' &&
        typeof position.y === 'number' &&
        Number.isFinite(position.x) &&
        Number.isFinite(position.y)
          ? { x: position.x, y: position.y }
          : { x: 60 + (index % 3) * 300, y: 60 + Math.floor(index / 3) * 200 },
      data: {
        kind: data.kind,
        params: isJsonObject(data.params) ? data.params : {},
        ...(typeof data.label === 'string' && data.label
          ? { label: data.label }
          : {}),
        ...(typeof data.artifact_id === 'string' && data.artifact_id
          ? { artifact_id: data.artifact_id }
          : {}),
        ...(typeof data.version_id === 'string' && data.version_id
          ? { version_id: data.version_id }
          : {}),
        ...(typeof data.definition_id === 'string' && data.definition_id
          ? { definition_id: data.definition_id }
          : {}),
        ...(typeof data.definition_version === 'number'
          ? { definition_version: data.definition_version }
          : {}),
      },
    });
  }
  const ids = new Set(nodes.map((node) => node.id));
  if (!nodes.length || ids.size !== nodes.length) return null;
  const edges: Edge[] = [];
  for (const item of raw.edges) {
    if (
      !isJsonObject(item) ||
      typeof item.id !== 'string' ||
      typeof item.source !== 'string' ||
      typeof item.target !== 'string' ||
      !ids.has(item.source) ||
      !ids.has(item.target)
    )
      return null;
    edges.push({ id: item.id, source: item.source, target: item.target });
  }
  return {
    name: text(raw.name, 160) || '我的檢測流程',
    summary: text(raw.summary, 400),
    nodes,
    edges,
    projectId: text(raw.project_id, 128) || null,
    ready: raw.ready !== false,
    todos: texts(raw.todos),
    warnings: texts(raw.warnings),
  };
}

function PipelineNodeView({ id, data, selected }: NodeProps<PipelineNode>) {
  // Agent edits glow and carry a short diff badge that fades on its own.
  const change: ChangeRecord | undefined = useAgentChange('pipeline', id);
  const title = data.label ?? pipelineLabels[data.kind];
  return (
    <HelpTip
      title={title}
      description={
        data.kind === 'custom_logic'
          ? undefined
          : pipelineDescriptions[data.kind]
      }
    >
      <div
        className={`cf-node ${selected ? 'selected' : ''} ${data.kind === 'custom_logic' ? 'custom' : ''}`}
        data-agent-state={change?.kind}
      >
        {change && (
          <>
            <span
              key={`glow-${change.at}`}
              className="cf-agent-glow"
              data-kind={change.kind}
              aria-hidden
            />
            <span
              key={`diff-${change.at}`}
              className="cf-agent-diff"
              data-kind={change.kind}
              title={change.label || AGENT_BADGES[change.kind]}
            >
              {change.label || AGENT_BADGES[change.kind]}
            </span>
          </>
        )}
        {data.kind !== 'input' && (
          <Handle type="target" position={Position.Left} />
        )}
        <small>{data.kind === 'custom_logic' ? '自訂功能' : '內建節點'}</small>
        <strong>{title}</strong>
        {data.kind === 'custom_logic' && (
          <span>版本 {data.definition_version ?? '—'}</span>
        )}
        {data.kind !== 'result' && (
          <Handle type="source" position={Position.Right} />
        )}
      </div>
    </HelpTip>
  );
}

// Smooth-step wire that draws itself in when an Agent step adds it.
function PipelineEdge({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  style,
  markerStart,
  markerEnd,
  interactionWidth,
}: EdgeProps) {
  const change: ChangeRecord | undefined = useAgentChange(
    'pipeline',
    `edge:${id}`,
  );
  const [path] = getSmoothStepPath({
    sourceX,
    sourceY,
    sourcePosition,
    targetX,
    targetY,
    targetPosition,
  });
  return (
    <>
      <BaseEdge
        path={path}
        style={style}
        markerStart={markerStart}
        markerEnd={markerEnd}
        interactionWidth={interactionWidth}
      />
      {change && (
        <path
          key={change.at}
          d={path}
          pathLength={1}
          className="cf-agent-edge"
          data-kind={change.kind}
        />
      )}
    </>
  );
}

const nodeTypes = { pipeline: PipelineNodeView };
const edgeTypes = { pipeline: PipelineEdge };
const defaultEdgeOptions = { type: 'pipeline' };
const builtinKinds = Object.keys(pipelineLabels).filter(
  (kind) => kind !== 'custom_logic',
) as PipelineKind[];
const json = (value: unknown) => JSON.stringify(value, null, 2);

function PipelineCanvas({
  project,
  disabled = false,
  active = true,
  editPipelineRequest,
  pipelineRevision = 0,
  onPipelinesChanged,
}: PipelineWorkbenchProps) {
  const [nodes, setNodes] = useState<PipelineNode[]>([]);
  const [edges, setEdges] = useState<Edge[]>([]);
  const [name, setName] = useState('我的檢測流程');
  const [definitions, setDefinitions] = useState<CustomDefinition[]>([]);
  const [pipelines, setPipelines] = useState<Pipeline[]>([]);
  const [artifacts, setArtifacts] = useState<TrainingArtifact[]>([]);
  const [versions, setVersions] = useState<InspectionVersion[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [loadedId, setLoadedId] = useState('');
  const [selectedPipelineId, setSelectedPipelineId] = useState('');
  const [dirty, setDirty] = useState(false);
  const [showEditor, setShowEditor] = useState(false);
  const [editingDefinition, setEditingDefinition] = useState<
    CustomDefinition | undefined
  >();
  const [editingNodeId, setEditingNodeId] = useState<string | null>(null);
  const [editorAgentPrompt, setEditorAgentPrompt] = useState('');
  const [editorKey, setEditorKey] = useState(0);
  const [imageId, setImageId] = useState(project.images[0]?.id ?? '');
  const [preview, setPreview] = useState<FramePayload | null>(null);
  const [busy, setBusy] = useState<Busy>(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [agentUndo, setAgentUndo] = useState<AgentUndo | null>(null);
  // Timeline sentence of the Agent step currently editing this canvas.
  const [agentStep, setAgentStep] = useState<string | null>(null);
  // Parameters the last Agent step changed, highlighted in the inspector.
  const [agentFlash, setAgentFlash] = useState<
    (ParameterFlash & { nodeId: string }) | null
  >(null);
  // The node whose 開啟節點操作 dialog you have open.
  const [dialogNodeId, setDialogNodeId] = useState<string | null>(null);
  const [showValidation, setShowValidation] = useState(false);
  const selected = nodes.find((node) => node.id === selectedId);
  const definition = definitions.find(
    (item) =>
      item.id === selected?.data.definition_id &&
      item.version === selected?.data.definition_version,
  );
  const referenceImage = project.images.find((image) => image.id === imageId);
  const issues = validatePipeline(nodes, edges);
  const locked = disabled || busy !== null;
  const undoAvailable =
    agentUndo !== null &&
    agentUndo.applied ===
      applicationContext({ project_id: project.id, name, nodes, edges });
  const handledEditRequest = useRef<number | null>(null);
  const pendingFit = useRef<FitViewOptions | null>(null);
  const canvasRef = useRef<HTMLDivElement>(null);
  const inspectorRef = useRef<HTMLElement>(null);
  const editorHandle = useRef<CustomNodeEditorHandle>(null);
  const live = useRef<LiveCanvas | null>(null);
  const actions = useRef<PipelineActions | null>(null);
  // The Agent's latest generation; its outcome stays for a repeated request.
  const draftRun = useRef<{
    request: string;
    session: number;
    promise: Promise<CustomNodeDraftOutcome>;
    outcome?: CustomNodeDraftOutcome;
    metered?: boolean;
  } | null>(null);
  const { fitView, fitBounds, getViewport, getInternalNode, setViewport } =
    useReactFlow();
  const store = useStoreApi<PipelineNode>();
  const nodesInitialized = useNodesInitialized();

  // Content that replaces the draft (Agent steps, 復原) asks for a fit. The
  // first content after a page load is framed by React Flow (fitView), like
  // the first node you add to an empty canvas (addNode); your own loads keep
  // the camera, as before J.A.R.V.I.S.
  useEffect(() => {
    if (!active || !nodesInitialized || !pendingFit.current) return;
    const frame = requestAnimationFrame(() => {
      const options = pendingFit.current;
      pendingFit.current = null;
      if (options) void fitView(options);
    });
    return () => cancelAnimationFrame(frame);
  }, [active, nodesInitialized, nodes, fitView]);

  // An Agent parameter highlight fades with the node's diff badge.
  useEffect(() => {
    if (!agentFlash) return;
    const timer = setTimeout(() => setAgentFlash(null), PARAM_FLASH_MS);
    return () => clearTimeout(timer);
  }, [agentFlash]);

  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    void Promise.allSettled([
      api<CustomDefinition[]>(
        '/custom-nodes',
        'GET',
        undefined,
        controller.signal,
      ),
      api<Pipeline[]>(
        `/projects/${project.id}/pipelines`,
        'GET',
        undefined,
        controller.signal,
      ),
      api<TrainingArtifact[]>(
        `/projects/${project.id}/artifacts`,
        'GET',
        undefined,
        controller.signal,
      ),
      api<InspectionVersion[]>(
        `/projects/${project.id}/versions`,
        'GET',
        undefined,
        controller.signal,
      ),
    ]).then(([custom, saved, models, published]) => {
      if (controller.signal.aborted) return;
      if (custom.status === 'fulfilled')
        setDefinitions((current) => [
          ...custom.value,
          ...current.filter(
            (item) =>
              !custom.value.some(
                (updated) =>
                  updated.id === item.id && updated.version === item.version,
              ),
          ),
        ]);
      if (saved.status === 'fulfilled') {
        setPipelines(saved.value);
        setSelectedPipelineId((current) =>
          saved.value.some((item) => item.id === current) ? current : '',
        );
      }
      if (models.status === 'fulfilled') setArtifacts(models.value);
      if (published.status === 'fulfilled') setVersions(published.value);
      const failures = [custom, saved, models, published].filter(
        (result) => result.status === 'rejected',
      );
      if (failures.length)
        setError(
          failures
            .map((result) =>
              errorText((result as PromiseRejectedResult).reason),
            )
            .join('\n'),
        );
    });
    return () => controller.abort();
  }, [project.id, active, pipelineRevision]);

  // ---------------------------------------------------------------------
  // Draft updates shared by the canvas UI and Agent steps.

  function draftOf(state: LiveCanvas): ApplicationDraft {
    return {
      project_id: state.project.id,
      name: state.name,
      nodes: state.nodes,
      edges: state.edges,
    };
  }

  // Applies a pure graph update to React state and to the live snapshot, so
  // the next Agent step sees it even before React re-renders.
  function commitGraph(update: {
    nodes?: (list: PipelineNode[]) => PipelineNode[];
    edges?: (list: Edge[]) => Edge[];
    name?: string;
  }) {
    const state = live.current;
    const { nodes: nodesUpdate, edges: edgesUpdate, name: nextName } = update;
    if (nodesUpdate) {
      if (state) state.nodes = nodesUpdate(state.nodes);
      setNodes(nodesUpdate);
    }
    if (edgesUpdate) {
      if (state) state.edges = edgesUpdate(state.edges);
      setEdges(edgesUpdate);
    }
    if (nextName !== undefined) {
      if (state) state.name = nextName;
      setName(nextName);
    }
    if (state) state.dirty = true;
    setDirty(true);
    setNotice('');
  }

  // Records an Agent edit for the one-click undo. Consecutive edits of one
  // run share the snapshot taken before the first of them.
  function rememberAgentEdit(before: ApplicationDraft) {
    const state = live.current;
    if (!state) return;
    const runId = useAgentUi.getState().activeRun?.id ?? null;
    const previous = applicationContext(before);
    const applied = applicationContext(draftOf(state));
    setAgentUndo((current) => {
      const continuing =
        current !== null &&
        current.runId === runId &&
        current.applied === previous;
      return {
        draft: continuing ? current.draft : before,
        applied,
        runId,
        count: (continuing ? current.count : 0) + 1,
      };
    });
  }

  function selectNode(id: string | null) {
    const update = (list: PipelineNode[]) =>
      list.map((node) => {
        const next = node.id === id;
        return Boolean(node.selected) === next
          ? node
          : { ...node, selected: next };
      });
    const state = live.current;
    if (state) {
      state.nodes = update(state.nodes);
      state.selectedId = id;
    }
    setNodes(update);
    setSelectedId(id);
  }

  function addDefinitions(list: CustomDefinition[]) {
    if (!list.length) return;
    const merge = (current: CustomDefinition[]) => [
      ...current,
      ...list.filter(
        (item) =>
          !current.some(
            (other) => other.id === item.id && other.version === item.version,
          ),
      ),
    ];
    const state = live.current;
    if (state) state.definitions = merge(state.definitions);
    setDefinitions(merge);
  }

  async function fetchMissingDefinitions(list: PipelineNode[]) {
    const known = live.current?.definitions ?? definitions;
    const wanted = new Map<string, { id: string; version: number }>();
    for (const node of list) {
      const { definition_id: id, definition_version: version } = node.data;
      if (node.data.kind !== 'custom_logic' || !id || !version) continue;
      if (known.some((item) => item.id === id && item.version === version))
        continue;
      wanted.set(`${id}@${version}`, { id, version });
    }
    if (!wanted.size) return '';
    const fetched = await Promise.allSettled(
      [...wanted.values()].map(({ id, version }) =>
        api<CustomDefinition>(`/custom-nodes/${id}/versions/${version}`),
      ),
    );
    addDefinitions(
      fetched.flatMap((result) =>
        result.status === 'fulfilled' ? [result.value] : [],
      ),
    );
    const failure = fetched.find((result) => result.status === 'rejected');
    return failure?.status === 'rejected' ? errorText(failure.reason) : '';
  }

  async function definitionFor(node: PipelineNode) {
    const { definition_id: id, definition_version: version } = node.data;
    const known = (live.current?.definitions ?? definitions).find(
      (item) => item.id === id && item.version === version,
    );
    if (known || !id || !version) return known;
    try {
      const fetched = await api<CustomDefinition>(
        `/custom-nodes/${id}/versions/${version}`,
      );
      addDefinitions([fetched]);
      return fetched;
    } catch {
      return undefined;
    }
  }

  async function fieldsFor(
    node: PipelineNode,
  ): Promise<Record<string, ParameterSchema>> {
    if (node.data.kind !== 'custom_logic')
      return pipelineBuiltinSchemas[node.data.kind] ?? {};
    return (await definitionFor(node))?.params_schema.properties ?? {};
  }

  function addNode(kind: PipelineKind, custom?: CustomDefinition) {
    const existing = live.current?.nodes ?? nodes;
    const node = buildNode(
      kind,
      custom,
      crypto.randomUUID(),
      freePipelinePosition(existing),
    );
    commitGraph({
      nodes: (current) => [
        ...current.map((item) => ({ ...item, selected: false })),
        { ...node, selected: true },
      ],
    });
    setSelectedId(node.id);
    if (live.current) live.current.selectedId = node.id;
    // The first node of an empty canvas is framed as after a page load (React
    // Flow's queued fit, run once it is measured); later ones move the camera
    // only when they land off-screen.
    if (existing.length) void revealNode(node.id);
    else
      store.setState({ fitViewQueued: true, fitViewOptions: FIRST_NODE_FIT });
    return node;
  }

  // Pans just far enough to show a node you added by hand, zooming out only
  // when it is larger than the canvas; a node you can see keeps the camera.
  async function revealNode(id: string) {
    const node = await waitUntil(() => {
      const internal = getInternalNode(id);
      return internal?.measured.width && internal.measured.height
        ? internal
        : null;
    }, 600);
    if (!node || !canvasVisible()) return;
    const { width, height, minZoom } = store.getState();
    const { x, y, zoom } = getViewport();
    const { x: left, y: top } = node.internals.positionAbsolute;
    const nodeWidth = node.measured.width ?? 0;
    const nodeHeight = node.measured.height ?? 0;
    if (
      left * zoom + x >= 0 &&
      top * zoom + y >= 0 &&
      (left + nodeWidth) * zoom + x <= width &&
      (top + nodeHeight) * zoom + y <= height
    )
      return;
    const margin = 16;
    const scale = Math.max(
      minZoom,
      Math.min(
        zoom,
        (width - 2 * margin) / nodeWidth,
        (height - 2 * margin) / nodeHeight,
      ),
    );
    // Zoom around the canvas centre, then take the shortest pan.
    const shift = (start: number, size: number, extent: number) =>
      start < margin
        ? margin - start
        : start + size > extent - margin
          ? extent - margin - start - size
          : 0;
    let nextX = width / 2 - ((width / 2 - x) / zoom) * scale;
    let nextY = height / 2 - ((height / 2 - y) / zoom) * scale;
    nextX += shift(left * scale + nextX, nodeWidth * scale, width);
    nextY += shift(top * scale + nextY, nodeHeight * scale, height);
    // Linear, so a pan never dips the zoom mid-way (d3's default does).
    void setViewport(
      { x: nextX, y: nextY, zoom: scale },
      {
        duration: prefersReducedMotion() ? 0 : CAMERA_MS,
        interpolate: 'linear',
      },
    );
  }

  function patchSelected(patch: Partial<PipelineNode['data']>) {
    setNodes((current) =>
      current.map((node) =>
        node.id === selectedId
          ? { ...node, data: { ...node.data, ...patch } }
          : node,
      ),
    );
    setDirty(true);
    setNotice('');
  }

  function connect(connection: Connection) {
    setEdges((current) =>
      addEdge({ ...connection, id: crypto.randomUUID() }, current),
    );
    setDirty(true);
    setNotice('');
  }

  function openEditor(
    custom?: CustomDefinition,
    nodeId?: string,
    agentPrompt = '',
  ) {
    setEditingDefinition(custom);
    setEditingNodeId(nodeId ?? null);
    setEditorAgentPrompt(agentPrompt);
    setEditorKey((value) => value + 1);
    setShowEditor(true);
  }

  async function editSelectedDefinition() {
    if (!selected?.data.definition_id) return;
    try {
      const existing =
        definition ??
        (await api<CustomDefinition>(
          `/custom-nodes/${selected.data.definition_id}/versions/${selected.data.definition_version}`,
        ));
      openEditor(existing, selected.id);
    } catch (reason) {
      setError(errorText(reason));
    }
  }

  // Loads a saved pipeline into the canvas. Callers decide whether unsaved
  // changes may be replaced (the person confirms; Agent steps refuse). Only
  // an Agent load frames the graph (`frame`); yours keeps the camera.
  async function loadPipeline(
    id: string,
    frame = false,
  ): Promise<{ pipeline: Pipeline } | { error: string }> {
    setBusy('load');
    setError('');
    if (live.current) live.current.busy = 'load';
    try {
      const saved = await api<Pipeline>(
        `/projects/${project.id}/pipelines/${id}`,
      );
      const loadedNodes: PipelineNode[] = saved.nodes.map((node) => ({
        ...node,
        type: 'pipeline',
      }));
      setNodes(loadedNodes);
      setEdges(saved.edges);
      setName(saved.name);
      setLoadedId(saved.id);
      setSelectedPipelineId(saved.id);
      setDirty(false);
      setSelectedId(null);
      setPreview(null);
      const state = live.current;
      if (state)
        Object.assign(state, {
          nodes: loadedNodes,
          edges: saved.edges,
          name: saved.name,
          loadedId: saved.id,
          dirty: false,
          selectedId: null,
        });
      // Loaded nodes keep their saved ids: marks of the replaced draft would
      // land on them (a node J.A.R.V.I.S. removed would come back faded).
      useAgentUi.getState().clearChanges('pipeline');
      if (frame) pendingFit.current = AGENT_FIT;
      setNotice(
        `已載入「${saved.name}」v${saved.version}。修改後可另存新版本。`,
      );
      const failure = await fetchMissingDefinitions(saved.nodes);
      if (failure) setError(failure);
      return { pipeline: saved };
    } catch (reason) {
      const message = errorText(reason);
      setError(message);
      return { error: message };
    } finally {
      setBusy(null);
      if (live.current) live.current.busy = null;
    }
  }

  async function load(id: string) {
    if (!id) return;
    if (
      dirty &&
      !window.confirm(
        '目前應用畫布有未保存的修改。要載入所選流程並取代草稿嗎？',
      )
    )
      return;
    await loadPipeline(id);
  }

  useEffect(() => {
    if (
      !active ||
      !editPipelineRequest ||
      editPipelineRequest.projectId !== project.id ||
      handledEditRequest.current === editPipelineRequest.nonce
    )
      return;
    handledEditRequest.current = editPipelineRequest.nonce;
    actions.current?.loadRequested(editPipelineRequest.id);
  }, [active, editPipelineRequest, project.id]);

  async function refreshLibrary() {
    setBusy('load');
    setError('');
    try {
      const [custom, models] = await Promise.all([
        api<CustomDefinition[]>('/custom-nodes'),
        api<TrainingArtifact[]>(`/projects/${project.id}/artifacts`),
      ]);
      setDefinitions((current) => [
        ...custom,
        ...current.filter(
          (item) =>
            !custom.some(
              (updated) =>
                updated.id === item.id && updated.version === item.version,
            ),
        ),
      ]);
      setArtifacts(models);
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
    }
  }

  async function save() {
    setShowValidation(true);
    setError('');
    setNotice('');
    if (issues.length) return;
    setBusy('save');
    try {
      const saved = await api<Pipeline>(
        `/projects/${project.id}/pipelines`,
        'POST',
        {
          name,
          nodes: nodes.map(({ id, position, data }) => ({
            id,
            position,
            data: {
              kind: data.kind,
              label: data.label,
              artifact_id: data.artifact_id,
              version_id: data.version_id,
              definition_id: data.definition_id,
              definition_version: data.definition_version,
              params: data.params,
            },
          })),
          edges: edges.map(({ id, source, target }) => ({
            id,
            source,
            target,
          })),
        },
      );
      setPipelines((current) => [saved, ...current]);
      onPipelinesChanged?.();
      setLoadedId(saved.id);
      setSelectedPipelineId(saved.id);
      setDirty(false);
      setNotice(
        `已保存「${saved.name}」v${saved.version}，可到「影片與即時檢測」載入。`,
      );
      // The person saved: an Agent step waiting for this handoff continues.
      notifyAgentHandoff('pipeline.save', {
        pipeline_id: saved.id,
        name: saved.name,
        version: saved.version,
      });
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
    }
  }

  async function deleteSelectedPipeline() {
    const selectedPipeline = pipelines.find(
      (item) => item.id === selectedPipelineId,
    );
    if (
      !selectedPipeline ||
      !window.confirm(
        `確定刪除「${selectedPipeline.name}」v${selectedPipeline.version}？此版本將無法再載入。`,
      )
    )
      return;
    setBusy('delete');
    setError('');
    try {
      await api(
        `/projects/${project.id}/pipelines/${selectedPipeline.id}`,
        'DELETE',
      );
      setPipelines((current) =>
        current.filter((item) => item.id !== selectedPipeline.id),
      );
      setSelectedPipelineId('');
      if (loadedId === selectedPipeline.id) {
        setLoadedId('');
        setDirty(true);
        setPreview(null);
      }
      setNotice(
        `已刪除「${selectedPipeline.name}」v${selectedPipeline.version}。`,
      );
      onPipelinesChanged?.();
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
    }
  }

  function resetCanvas(nextName: string) {
    setNodes([]);
    setEdges([]);
    setLoadedId('');
    setSelectedPipelineId('');
    setSelectedId(null);
    setDirty(false);
    setName(nextName);
    setPreview(null);
    setShowValidation(false);
    setError('');
    setNotice('已建立空白流程。');
    const state = live.current;
    if (state)
      Object.assign(state, {
        nodes: [],
        edges: [],
        loadedId: '',
        selectedId: null,
        dirty: false,
        name: nextName,
      });
  }

  function newBlankPipeline() {
    if (
      dirty &&
      !window.confirm(
        '目前應用畫布有未保存的修改。要建立空白流程並取代草稿嗎？',
      )
    )
      return false;
    resetCanvas('我的檢測流程');
    return true;
  }

  function undoAgentEdits() {
    if (!agentUndo) return;
    setNodes(agentUndo.draft.nodes);
    setEdges(agentUndo.draft.edges);
    setName(agentUndo.draft.name);
    setSelectedId(null);
    setLoadedId('');
    setDirty(true);
    setPreview(null);
    setAgentFlash(null);
    pendingFit.current = UNDO_FIT;
    setAgentUndo(null);
    useAgentUi.getState().clearChanges('pipeline');
    setNotice('已復原 J.A.R.V.I.S. 的修改，請檢查後再保存流程版本。');
  }

  async function runPreview() {
    setBusy('preview');
    setError('');
    try {
      setPreview(
        await api<FramePayload>(
          `/projects/${project.id}/pipelines/${loadedId}/preview`,
          'POST',
          { image_id: imageId },
        ),
      );
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
    }
  }

  // ---------------------------------------------------------------------
  // Agent steps. Handlers read `live.current` (never render values) because
  // they span several renders, and they only change the unsaved draft.

  function canvasVisible() {
    const element = canvasRef.current;
    const { width, height } = store.getState();
    return Boolean(
      live.current?.active &&
      element &&
      element.offsetParent !== null &&
      width > 0 &&
      height > 0,
    );
  }

  // React Flow frames the first nodes of the empty canvas once (fitView, as
  // before J.A.R.V.I.S.; addNode queues the same fit for your first node). A
  // step that puts nodes on the canvas frames them itself, so it cancels that
  // pending first fit (never a fit it asked for).
  function takeCamera() {
    const { fitViewQueued, fitViewResolver } = store.getState();
    if (fitViewQueued && !fitViewResolver)
      store.setState({ fitViewQueued: false });
  }

  async function moveCamera(bounds: {
    x: number;
    y: number;
    width: number;
    height: number;
  }) {
    const duration = prefersReducedMotion() ? 0 : CAMERA_MS;
    // d3 transitions pause in background tabs; never let one stall a step.
    await Promise.race([
      fitBounds(framedBounds(bounds), { padding: 0.2, duration }),
      sleep(duration + 120),
    ]);
  }

  // Brings `ids` into view, refitting the whole graph only when needed.
  async function ensureInView(ids: string[]) {
    const state = live.current;
    const element = canvasRef.current;
    if (!state || !element) return;
    if (!canvasVisible()) {
      pendingFit.current = AGENT_FIT;
      return;
    }
    const targets = pipelineBounds(
      state.nodes.filter((node) => ids.includes(node.id)),
    );
    const all = pipelineBounds(state.nodes);
    if (!targets || !all) return;
    const { x, y, zoom } = getViewport();
    const margin = 16;
    const inside =
      targets.x * zoom + x >= margin &&
      targets.y * zoom + y >= margin &&
      (targets.x + targets.width) * zoom + x <= element.clientWidth - margin &&
      (targets.y + targets.height) * zoom + y <= element.clientHeight - margin;
    if (!inside) await moveCamera(all);
  }

  async function focusOn(
    ctx: AgentCommandContext,
    anchor: string,
    label?: string,
  ) {
    if (ctx.signal.aborted || !live.current?.active) return;
    // A node or field changed a moment ago appears once React commits.
    if (!(await waitUntil(() => anchorVisible(anchor) || null, 600))) return;
    // The step may already point here (the run focuses the step anchor).
    if (ctx.signal.aborted) return;
    if (useAgentUi.getState().spotlight?.anchor === anchor) return;
    await ctx.focus(anchor, label);
  }

  // The run points at a result's anchor after the step returns, so the
  // element it names must exist by then (React commits asynchronously).
  async function awaitAnchor(anchor: string) {
    if (live.current?.active)
      await waitUntil(() => anchorVisible(anchor) || null, 600);
    return anchor;
  }

  // Selecting a node re-renders the inspector; wait until it shows `id`.
  async function inspectorShows(id: string) {
    await waitUntil(
      () => (inspectorRef.current?.dataset.nodeId === id ? true : null),
      600,
    );
  }

  // A visible beat between changes; skipped when nobody can see the canvas.
  // Resolves false when the step was paused or stopped meanwhile.
  async function beat(ctx: AgentCommandContext, ms: number) {
    if (ctx.signal.aborted) return false;
    if (!canvasVisible() || prefersReducedMotion()) return true;
    try {
      await ctx.settle(ms);
    } catch {
      // The run's waits reject once the step is interrupted.
    }
    return !ctx.signal.aborted;
  }

  function mark(
    ctx: AgentCommandContext,
    id: string,
    kind: AgentChange['kind'],
    label?: string,
  ) {
    ctx.markChange({
      scope: 'pipeline',
      id,
      kind,
      ...(label ? { label } : {}),
    });
  }

  async function findPipeline(id: string) {
    const known = live.current?.pipelines.find((item) => item.id === id);
    if (known) return known;
    try {
      const fresh = await api<Pipeline[]>(`/projects/${project.id}/pipelines`);
      setPipelines(fresh);
      if (live.current) live.current.pipelines = fresh;
      return fresh.find((item) => item.id === id);
    } catch {
      return undefined;
    }
  }

  async function findBinding(
    kind: 'detector' | 'classifier',
    versionId: string,
    artifactId: string,
  ): Promise<{ binding: ModelBinding } | { error: string }> {
    const state = live.current;
    if (!state) return { error: NOT_READY.error ?? '' };
    if (versionId) {
      let version = state.versions.find((item) => item.id === versionId);
      if (!version)
        try {
          const fresh = await api<InspectionVersion[]>(
            `/projects/${project.id}/versions`,
          );
          setVersions(fresh);
          state.versions = fresh;
          version = fresh.find((item) => item.id === versionId);
        } catch {
          version = undefined;
        }
      if (!version)
        return {
          error: '找不到這個檢測版本；請用 pipeline.catalog 確認可用的版本。',
        };
      if (version.method !== kind)
        return {
          error: `「${version.name}」是 ${version.method} 版本，不能用在 ${kind} 節點。`,
        };
      if (!version.valid)
        return {
          error: `「${version.name}」目前不可用${version.reason ? `：${version.reason}` : ''}。`,
        };
      if (artifactId && artifactId !== version.artifact_id)
        return { error: 'version 與 artifact 不屬於同一個模型。' };
      return {
        binding: {
          versionId: version.id,
          artifactId: version.artifact_id,
          name: version.name,
        },
      };
    }
    let artifact = state.artifacts.find((item) => item.id === artifactId);
    if (!artifact)
      try {
        const fresh = await api<TrainingArtifact[]>(
          `/projects/${project.id}/artifacts`,
        );
        setArtifacts(fresh);
        state.artifacts = fresh;
        artifact = fresh.find((item) => item.id === artifactId);
      } catch {
        artifact = undefined;
      }
    if (!artifact)
      return {
        error: '找不到這個模型產物；請用 pipeline.catalog 確認可用的模型。',
      };
    if (artifact.method !== kind)
      return {
        error: `這個模型是 ${artifact.method}，不能用在 ${kind} 節點。`,
      };
    if (artifact.status !== 'ready')
      return {
        error: `這個模型目前不可用${artifact.reason ? `：${artifact.reason}` : ''}。`,
      };
    return {
      binding: { artifactId: artifact.id, name: artifactName(artifact) },
    };
  }

  // Accepts 'id', 'id@3', {id, version} or a saved node name.
  async function findDefinition(
    raw: unknown,
    rawVersion: unknown,
  ): Promise<{ definition: CustomDefinition } | { error: string }> {
    let id = '';
    let version: number | undefined;
    if (typeof raw === 'string') {
      const match = /^(.+?)\s*[@#:]\s*v?(\d{1,6})$/.exec(raw.trim());
      id = (match ? match[1] : raw).trim();
      version = match ? Number(match[2]) : undefined;
    } else if (isJsonObject(raw)) {
      id = text(raw.id ?? raw.definition_id, 128);
      const value = raw.version ?? raw.definition_version;
      version = typeof value === 'number' ? value : undefined;
    }
    if (typeof rawVersion === 'number') version = rawVersion;
    else if (typeof rawVersion === 'string' && /^\d+$/.test(rawVersion))
      version = Number(rawVersion);
    if (!id)
      return {
        error: '新增 custom_logic 需要 definition（自訂節點 id，可加 @版本）。',
      };
    const pick = (list: CustomDefinition[]) => {
      const same = list.filter((item) => item.id === id || item.name === id);
      if (version !== undefined)
        return same.find((item) => item.version === version);
      return same.reduce<CustomDefinition | undefined>(
        (best, item) =>
          !best || (item.version ?? 0) > (best.version ?? 0) ? item : best,
        undefined,
      );
    };
    let found = pick(live.current?.definitions ?? definitions);
    if (!found)
      try {
        if (version !== undefined) {
          found = await api<CustomDefinition>(
            `/custom-nodes/${id}/versions/${version}`,
          );
          addDefinitions([found]);
        } else {
          const fresh = await api<CustomDefinition[]>('/custom-nodes');
          addDefinitions(fresh);
          found = pick(fresh);
        }
      } catch {
        found = undefined;
      }
    if (!found?.id || !found.version)
      return {
        error: `找不到已保存的自訂節點「${id}」${version ? ` v${version}` : ''}；請先用 pipeline.catalog 確認，或用 custom_node.draft 建立新節點。`,
      };
    return { definition: found };
  }

  async function applyRecipeCommand(
    args: CommandArgs,
    ctx: AgentCommandContext,
  ): Promise<AgentCommandResult> {
    const state = live.current;
    if (!state) return NOT_READY;
    const blocked = editBlocked(state);
    if (blocked) return { ok: false, error: blocked };
    const plan = readPlan(isJsonObject(args.plan) ? args.plan : args);
    if (!plan)
      return {
        ok: false,
        error: '收到的應用流程草稿格式不正確，請重新產生 recipe。',
      };
    if (plan.projectId && plan.projectId !== state.project.id)
      return {
        ok: false,
        error: '這份流程草稿屬於其他專案，請在目前專案重新產生。',
      };
    // Right after navigation React Flow may still be measuring its pane.
    if (state.active) await waitUntil(() => canvasVisible(), 600);
    const late = lateBlocked(state, ctx);
    if (late) return { ok: false, error: late };
    takeCamera();
    const animate = canvasVisible() && !prefersReducedMotion();
    const before = draftOf(state);
    const replaced = state.nodes.length;
    // Start from an empty canvas so each node visibly arrives in data-flow
    // order; the undo chip restores the previous draft.
    commitGraph({ nodes: () => [], edges: () => [], name: plan.name });
    setLoadedId('');
    setSelectedPipelineId('');
    setSelectedId(null);
    setPreview(null);
    setShowValidation(false);
    setAgentFlash(null);
    state.loadedId = '';
    state.selectedId = null;
    void fetchMissingDefinitions(plan.nodes).then((failure) => {
      if (failure) setError(failure);
    });
    const revealed = new Set<string>();
    const reveal = (list: PipelineNode[]) => {
      const fresh = list.filter((node) => !revealed.has(node.id));
      if (!fresh.length) return;
      fresh.forEach((node) => revealed.add(node.id));
      const arriving = plan.edges.filter(
        (edge) =>
          revealed.has(edge.source) &&
          revealed.has(edge.target) &&
          fresh.some(
            (node) => node.id === edge.source || node.id === edge.target,
          ),
      );
      commitGraph({
        nodes: (current) => [...current, ...fresh],
        edges: arriving.length
          ? (current) => [...current, ...arriving]
          : undefined,
      });
      fresh.forEach((node) => mark(ctx, node.id, 'added', '新增'));
      arriving.forEach((edge) => mark(ctx, `edge:${edge.id}`, 'added'));
    };
    try {
      if (animate) {
        const bounds = pipelineBounds(plan.nodes);
        if (bounds) await moveCamera(bounds);
        // The cursor follows the build without queueing travel requests.
        let travel: Promise<void> | null = null;
        for (const node of plan.nodes) {
          if (ctx.signal.aborted) break;
          reveal([node]);
          await ctx.settle(REVEAL_STEP_MS);
          if (!travel)
            travel = focusOn(ctx, `pnode:${node.id}`, pipelineNodeTitle(node))
              .catch(() => undefined)
              .finally(() => {
                travel = null;
              });
        }
        if (travel) await travel;
      }
    } catch {
      // Paused or stopped mid-build (the run's waits reject): finish below.
    }
    // Always leave the complete plan, with its undo point, even when the step
    // was interrupted: half a graph is harder to understand than a draft.
    reveal(plan.nodes);
    if (!animate) pendingFit.current = AGENT_FIT;
    rememberAgentEdit(before);
    const found = validatePipeline(state.nodes, state.edges);
    setShowValidation(!plan.ready || found.length > 0);
    setNotice(
      [
        `J.A.R.V.I.S. 已在畫布組合「${plan.name}」（尚未保存）。你可以調整節點、模型與參數，確認後再保存流程版本。`,
        ...[...plan.todos, ...plan.warnings]
          .slice(0, 4)
          .map((item) => `・${item}`),
      ].join('\n'),
    );
    return {
      ok: true,
      summary: `組合「${plan.name}」：${state.nodes.length} 個節點${found.length ? `，${found.length} 項待補` : ''}`,
      data: {
        ...graphFacts(state),
        ready: plan.ready && found.length === 0,
        ...(plan.todos.length ? { todos: plan.todos.slice(0, 6) } : {}),
        ...(replaced ? { replaced_nodes: replaced } : {}),
      },
      anchor: 'pipeline.canvas',
    };
  }

  async function addNodeCommand(
    args: CommandArgs,
    ctx: AgentCommandContext,
  ): Promise<AgentCommandResult> {
    const state = live.current;
    if (!state) return NOT_READY;
    const blocked = editBlocked(state);
    if (blocked) return { ok: false, error: blocked };
    const kind = text(args.kind, 40).toLowerCase();
    if (!isPipelineKind(kind))
      return {
        ok: false,
        error: `不支援的節點類型「${text(args.kind, 40)}」；可用：${Object.keys(pipelineLabels).join('、')}`,
      };
    if (state.nodes.length >= 40)
      return { ok: false, error: '應用流程最多 40 個節點。' };
    const existing = state.nodes.find((node) => node.data.kind === kind);
    if (existing && pipelineSingletonKinds.includes(kind))
      return {
        ok: false,
        error: `畫布已有「${pipelineNodeTitle(existing)}」（${pipelineNodeRef(state.nodes, existing)}）；每條流程只能有一個 ${kind}。`,
      };
    let custom: CustomDefinition | undefined;
    if (kind === 'custom_logic') {
      const found = await findDefinition(
        args.definition,
        args.definition_version ?? args.version,
      );
      if ('error' in found) return { ok: false, error: found.error };
      custom = found.definition;
    } else if (args.definition)
      return {
        ok: false,
        error: '只有 custom_logic 節點可以指定 definition。',
      };
    const afterRef =
      args.after === undefined || args.after === null || args.after === ''
        ? null
        : resolvePipelineNode(state.nodes, args.after);
    if (afterRef && 'error' in afterRef)
      return { ok: false, error: afterRef.error };
    const after = afterRef?.node;
    const downstream = after
      ? state.edges.find((edge) => edge.source === after.id)
      : undefined;
    if (after?.data.kind === 'result')
      return { ok: false, error: '結果輸出是流程終點，後面不能再接節點。' };
    if (after && kind === 'input')
      return {
        ok: false,
        error: '影像輸入必須在流程開頭，不能接在其他節點後面。',
      };
    if (kind === 'result' && downstream)
      return {
        ok: false,
        error: '結果輸出必須在流程最後；請接在最後一個節點之後。',
      };
    const owner = custom?.name ?? pipelineLabels[kind];
    const fields =
      custom?.params_schema.properties ?? pipelineBuiltinSchemas[kind] ?? {};
    let patch: JsonObject = {};
    if (args.params !== undefined && args.params !== null) {
      if (!isJsonObject(args.params))
        return { ok: false, error: 'params 必須是物件。' };
      const checked = checkPipelineParams(fields, args.params, owner);
      if (!checked.ok) return { ok: false, error: checked.error };
      patch = checked.params;
    }
    // The library gesture: point at the palette item, then place the node.
    await focusOn(
      ctx,
      custom
        ? `pipeline.palette.custom.${custom.id}@${custom.version}`
        : `pipeline.palette.${kind}`,
      owner,
    );
    const late = lateBlocked(state, ctx);
    if (late) return { ok: false, error: late };
    takeCamera();
    const id = crypto.randomUUID();
    const next = downstream
      ? state.nodes.find((node) => node.id === downstream.target)
      : undefined;
    const position = freePipelinePosition(
      state.nodes,
      after
        ? [
            ...(next
              ? [
                  {
                    x: (after.position.x + next.position.x) / 2,
                    y: Math.max(after.position.y, next.position.y) + 130,
                  },
                ]
              : []),
            { x: after.position.x + 260, y: after.position.y },
            { x: after.position.x, y: after.position.y + 150 },
            { x: after.position.x + 260, y: after.position.y + 150 },
          ]
        : [],
    );
    const node = buildNode(
      kind,
      custom,
      id,
      position,
      patch,
      text(args.label, 160),
    );
    const links: Edge[] = after
      ? [
          { id: crypto.randomUUID(), source: after.id, target: id },
          ...(downstream
            ? [
                {
                  id: crypto.randomUUID(),
                  source: id,
                  target: downstream.target,
                },
              ]
            : []),
        ]
      : [];
    const before = draftOf(state);
    commitGraph({
      nodes: (list) => [
        ...list.map((item) =>
          item.selected ? { ...item, selected: false } : item,
        ),
        { ...node, selected: true },
      ],
      edges: after
        ? (list) => [
            ...list.filter((edge) => edge.id !== downstream?.id),
            ...links,
          ]
        : undefined,
    });
    setSelectedId(id);
    state.selectedId = id;
    rememberAgentEdit(before);
    mark(ctx, id, 'added', '新增');
    links.forEach((edge) => mark(ctx, `edge:${edge.id}`, 'added'));
    await nextFrame();
    await ensureInView([id]);
    // The run then moves the cursor onto the new node (the step's result).
    return {
      ok: true,
      summary: after
        ? `加入「${owner}」，接在「${pipelineNodeTitle(after)}」之後`
        : `加入「${owner}」`,
      data: { node: pipelineNodeRef(state.nodes, node), ...graphFacts(state) },
      anchor: await awaitAnchor(`pnode:${id}`),
    };
  }

  async function removeNodeCommand(
    args: CommandArgs,
    ctx: AgentCommandContext,
  ): Promise<AgentCommandResult> {
    const state = live.current;
    if (!state) return NOT_READY;
    const blocked = editBlocked(state);
    if (blocked) return { ok: false, error: blocked };
    const resolved = resolvePipelineNode(state.nodes, args.node);
    if ('error' in resolved) return { ok: false, error: resolved.error };
    const target = resolved.node;
    const title = pipelineNodeTitle(target);
    const ref = pipelineNodeRef(state.nodes, target);
    await ensureInView([target.id]);
    await focusOn(ctx, `pnode:${target.id}`, title);
    const incoming = state.edges.filter((edge) => edge.target === target.id);
    const outgoing = state.edges.filter((edge) => edge.source === target.id);
    mark(ctx, target.id, 'removed', '移除');
    for (const edge of [...incoming, ...outgoing])
      mark(ctx, `edge:${edge.id}`, 'removed');
    if (!(await beat(ctx, REMOVE_FADE_MS))) {
      // Interrupted before anything changed: undo the "leaving" look.
      mark(ctx, target.id, 'targeted', '未移除');
      return { ok: false, error: '步驟已中斷，節點沒有移除。' };
    }
    const late = lateBlocked(state, ctx);
    if (late) {
      mark(ctx, target.id, 'targeted', '未移除');
      return { ok: false, error: late };
    }
    // Keep the chain intact when a middle node goes (A → X → B ⇒ A → B).
    const bridge =
      incoming.length === 1 &&
      outgoing.length === 1 &&
      incoming[0].source !== outgoing[0].target &&
      !state.edges.some(
        (edge) =>
          edge.source === incoming[0].source &&
          edge.target === outgoing[0].target,
      )
        ? {
            id: crypto.randomUUID(),
            source: incoming[0].source,
            target: outgoing[0].target,
          }
        : null;
    const before = draftOf(state);
    commitGraph({
      nodes: (list) => list.filter((node) => node.id !== target.id),
      edges: (list) => [
        ...list.filter(
          (edge) => edge.source !== target.id && edge.target !== target.id,
        ),
        ...(bridge ? [bridge] : []),
      ],
    });
    if (state.selectedId === target.id) selectNode(null);
    rememberAgentEdit(before);
    const from = bridge
      ? state.nodes.find((node) => node.id === bridge.source)
      : undefined;
    const to = bridge
      ? state.nodes.find((node) => node.id === bridge.target)
      : undefined;
    if (bridge) mark(ctx, `edge:${bridge.id}`, 'added');
    return {
      ok: true,
      summary:
        from && to
          ? `移除「${title}」，並把「${pipelineNodeTitle(from)}」接到「${pipelineNodeTitle(to)}」`
          : `移除「${title}」`,
      data: {
        removed: ref,
        ...(from && to
          ? {
              bridged: `${pipelineNodeRef(state.nodes, from)} → ${pipelineNodeRef(state.nodes, to)}`,
            }
          : {}),
        ...graphFacts(state),
      },
      anchor: to ? `pnode:${to.id}` : 'pipeline.canvas',
    };
  }

  function resolvePair(
    state: LiveCanvas,
    args: CommandArgs,
  ): { source: PipelineNode; target: PipelineNode } | { error: string } {
    const from = resolvePipelineNode(state.nodes, args.source);
    if ('error' in from) return { error: from.error };
    const to = resolvePipelineNode(state.nodes, args.target);
    if ('error' in to) return { error: to.error };
    return { source: from.node, target: to.node };
  }

  async function connectCommand(
    args: CommandArgs,
    ctx: AgentCommandContext,
  ): Promise<AgentCommandResult> {
    const state = live.current;
    if (!state) return NOT_READY;
    const blocked = editBlocked(state);
    if (blocked) return { ok: false, error: blocked };
    const pair = resolvePair(state, args);
    if ('error' in pair) return { ok: false, error: pair.error };
    const { source, target } = pair;
    const wire = `${pipelineNodeTitle(source)}」→「${pipelineNodeTitle(target)}`;
    if (source.id === target.id)
      return { ok: false, error: '不能把節點連到自己。' };
    if (source.data.kind === 'result')
      return { ok: false, error: '結果輸出是流程終點，沒有輸出端。' };
    if (target.data.kind === 'input')
      return { ok: false, error: '影像輸入是流程起點，沒有輸入端。' };
    if (
      state.edges.some(
        (edge) => edge.source === source.id && edge.target === target.id,
      )
    )
      return {
        ok: true,
        summary: `「${wire}」已經連接`,
        data: graphFacts(state),
        anchor: `pnode:${target.id}`,
      };
    if (reaches(state.edges, target.id, source.id))
      return {
        ok: false,
        error: `「${pipelineNodeTitle(target)}」在「${pipelineNodeTitle(source)}」上游，這條線會形成迴圈。`,
      };
    // A linear flow has one wire per port: the new wire replaces old ones.
    const replaced = state.edges.filter(
      (edge) => edge.source === source.id || edge.target === target.id,
    );
    const replacedText = replaced.map((edge) => {
      const a = state.nodes.find((node) => node.id === edge.source);
      const b = state.nodes.find((node) => node.id === edge.target);
      return a && b
        ? `${pipelineNodeRef(state.nodes, a)} → ${pipelineNodeRef(state.nodes, b)}`
        : '舊連線';
    });
    await ensureInView([source.id, target.id]);
    await focusOn(ctx, `pnode:${source.id}`, pipelineNodeTitle(source));
    const late = lateBlocked(state, ctx);
    if (late) return { ok: false, error: late };
    const edge: Edge = {
      id: crypto.randomUUID(),
      source: source.id,
      target: target.id,
    };
    const before = draftOf(state);
    commitGraph({
      edges: (list) => [
        ...list.filter((item) => !replaced.some((old) => old.id === item.id)),
        edge,
      ],
    });
    rememberAgentEdit(before);
    mark(ctx, `edge:${edge.id}`, 'added');
    mark(ctx, target.id, 'changed', '已連接');
    // The wire draws itself while the run carries the cursor to the target.
    return {
      ok: true,
      summary: `連接「${wire}」${replaced.length ? `（取代 ${replaced.length} 條舊連線）` : ''}`,
      data: {
        ...(replaced.length ? { replaced: replacedText } : {}),
        ...graphFacts(state),
      },
      anchor: `pnode:${target.id}`,
    };
  }

  async function disconnectCommand(
    args: CommandArgs,
    ctx: AgentCommandContext,
  ): Promise<AgentCommandResult> {
    const state = live.current;
    if (!state) return NOT_READY;
    const blocked = editBlocked(state);
    if (blocked) return { ok: false, error: blocked };
    const pair = resolvePair(state, args);
    if ('error' in pair) return { ok: false, error: pair.error };
    const { source, target } = pair;
    const edge = state.edges.find(
      (item) => item.source === source.id && item.target === target.id,
    );
    if (!edge)
      return {
        ok: false,
        error: `「${pipelineNodeTitle(source)}」與「${pipelineNodeTitle(target)}」之間沒有連線。`,
      };
    await ensureInView([source.id, target.id]);
    await focusOn(ctx, `pnode:${source.id}`, pipelineNodeTitle(source));
    mark(ctx, `edge:${edge.id}`, 'removed');
    if (!(await beat(ctx, REMOVE_FADE_MS)))
      return { ok: false, error: '步驟已中斷，連線沒有中斷。' };
    const late = lateBlocked(state, ctx);
    if (late) return { ok: false, error: late };
    const before = draftOf(state);
    commitGraph({
      edges: (list) => list.filter((item) => item.id !== edge.id),
    });
    rememberAgentEdit(before);
    mark(ctx, target.id, 'changed', '已中斷');
    return {
      ok: true,
      summary: `中斷「${pipelineNodeTitle(source)}」→「${pipelineNodeTitle(target)}」`,
      data: graphFacts(state),
      anchor: `pnode:${target.id}`,
    };
  }

  async function setParamsCommand(
    args: CommandArgs,
    ctx: AgentCommandContext,
  ): Promise<AgentCommandResult> {
    const state = live.current;
    if (!state) return NOT_READY;
    const blocked = editBlocked(state);
    if (blocked) return { ok: false, error: blocked };
    const resolved = resolvePipelineNode(state.nodes, args.node);
    if ('error' in resolved) return { ok: false, error: resolved.error };
    const target = resolved.node;
    const title = pipelineNodeTitle(target);
    if (args.params !== undefined && !isJsonObject(args.params))
      return { ok: false, error: 'params 必須是物件。' };
    const label = args.label === undefined ? undefined : text(args.label, 160);
    const fields = await fieldsFor(target);
    let patch: JsonObject = {};
    if (isJsonObject(args.params)) {
      const checked = checkPipelineParams(fields, args.params, title);
      if (!checked.ok) return { ok: false, error: checked.error };
      patch = checked.params;
    }
    const keys = Object.keys(patch);
    if (!keys.length && label === undefined)
      return { ok: false, error: '請提供要修改的 params。' };
    // Show where the change happens: select the node so its settings open.
    await ensureInView([target.id]);
    await focusOn(ctx, `pnode:${target.id}`, title);
    const late = lateBlocked(state, ctx);
    if (late) return { ok: false, error: late };
    selectNode(target.id);
    const merge = (params: JsonObject) => {
      const merged = { ...params };
      for (const [key, value] of Object.entries(patch)) {
        if (value === null) delete merged[key];
        else merged[key] = value;
      }
      return merged;
    };
    const previous =
      state.nodes.find((node) => node.id === target.id)?.data.params ??
      target.data.params;
    const before = draftOf(state);
    commitGraph({
      nodes: (list) =>
        list.map((node) =>
          node.id === target.id
            ? {
                ...node,
                data: {
                  ...node.data,
                  ...(label !== undefined ? { label: label || undefined } : {}),
                  params: keys.length
                    ? merge(node.data.params)
                    : node.data.params,
                },
              }
            : node,
        ),
    });
    rememberAgentEdit(before);
    const diff = keys.length
      ? pipelineParamDiff(fields, previous, merge(previous), keys)
      : `名稱 → ${label || pipelineLabels[target.data.kind]}`;
    mark(ctx, target.id, 'changed', diff);
    // `at` only has to change between flashes to restart the highlight.
    if (keys.length)
      setAgentFlash((current) => ({
        nodeId: target.id,
        keys,
        at: (current?.at ?? 0) + 1,
      }));
    await inspectorShows(target.id);
    // The run then points at the changed field while it flashes.
    const fieldAnchor = keys.length
      ? await awaitAnchor(`pipeline.param.${keys[0]}`)
      : '';
    return {
      ok: true,
      summary: `更新「${title}」：${diff}`,
      data: {
        node: pipelineNodeRef(state.nodes, target),
        ...(keys.length ? { changed: keys } : {}),
        ...graphFacts(state),
      },
      anchor:
        fieldAnchor && anchorVisible(fieldAnchor)
          ? fieldAnchor
          : `pnode:${target.id}`,
    };
  }

  async function setModelCommand(
    args: CommandArgs,
    ctx: AgentCommandContext,
  ): Promise<AgentCommandResult> {
    const state = live.current;
    if (!state) return NOT_READY;
    const blocked = editBlocked(state);
    if (blocked) return { ok: false, error: blocked };
    const resolved = resolvePipelineNode(state.nodes, args.node);
    if ('error' in resolved) return { ok: false, error: resolved.error };
    const target = resolved.node;
    const title = pipelineNodeTitle(target);
    const kind = target.data.kind;
    if (kind !== 'detector' && kind !== 'classifier')
      return {
        ok: false,
        error: `「${title}」不是物件偵測或分類模型節點，不能指定模型。`,
      };
    const versionId = text(args.version_id ?? args.version, 128);
    const artifactId = text(args.artifact_id ?? args.artifact, 128);
    if (!versionId && !artifactId)
      return {
        ok: false,
        error: '請指定 version（已保存的檢測版本）或 artifact（模型產物）。',
      };
    const found = await findBinding(kind, versionId, artifactId);
    if ('error' in found) return { ok: false, error: found.error };
    const { binding } = found;
    await ensureInView([target.id]);
    await focusOn(ctx, `pnode:${target.id}`, title);
    const late = lateBlocked(state, ctx);
    if (late) return { ok: false, error: late };
    selectNode(target.id);
    await inspectorShows(target.id);
    await focusOn(ctx, 'pipeline.model-select', binding.name);
    const later = lateBlocked(state, ctx);
    if (later) return { ok: false, error: later };
    const current = state.nodes.find((node) => node.id === target.id);
    const droppedThresholds =
      Boolean(binding.versionId) &&
      (current?.data.params.confidence !== undefined ||
        current?.data.params.iou !== undefined);
    const before = draftOf(state);
    commitGraph({
      nodes: (list) =>
        list.map((node) =>
          node.id === target.id
            ? { ...node, data: bindModel(node.data, binding) }
            : node,
        ),
    });
    rememberAgentEdit(before);
    mark(
      ctx,
      target.id,
      'changed',
      `模型：${binding.name.length > 14 ? `${binding.name.slice(0, 13)}…` : binding.name}`,
    );
    return {
      ok: true,
      summary: `「${title}」改用「${binding.name}」`,
      data: {
        node: pipelineNodeRef(state.nodes, target),
        model: binding.name,
        ...(droppedThresholds
          ? {
              note: '改用已保存版本會沿用版本門檻，已移除節點上的 confidence／iou',
            }
          : {}),
        ...graphFacts(state),
      },
      // Close on the node, whose badge now names the model.
      anchor: `pnode:${target.id}`,
    };
  }

  async function loadCommand(
    args: CommandArgs,
    ctx: AgentCommandContext,
  ): Promise<AgentCommandResult> {
    const state = live.current;
    if (!state) return NOT_READY;
    const blocked = editBlocked(state);
    if (blocked) return { ok: false, error: blocked };
    if (state.dirty) return { ok: false, error: DIRTY_BLOCK };
    const id = text(args.pipeline_id ?? args.pipeline ?? args.id, 128);
    if (!id) return { ok: false, error: '請指定要載入的應用流程。' };
    const target = await findPipeline(id);
    if (!target)
      return {
        ok: false,
        error: '找不到這個應用流程；請先查詢可用的應用流程參照。',
      };
    await focusOn(ctx, 'pipeline.select', '已保存流程');
    setSelectedPipelineId(target.id);
    if (!(await beat(ctx, 260)))
      return { ok: false, error: '步驟已中斷，沒有載入流程。' };
    await focusOn(ctx, 'pipeline.load', `載入「${target.name}」`);
    const late = lateBlocked(state, ctx);
    if (late) return { ok: false, error: late };
    takeCamera();
    const outcome = await loadPipeline(target.id, true);
    if ('error' in outcome) return { ok: false, error: outcome.error };
    return {
      ok: true,
      summary: `載入「${outcome.pipeline.name}」v${outcome.pipeline.version}`,
      data: {
        name: outcome.pipeline.name,
        version: outcome.pipeline.version,
        ...graphFacts(state),
      },
      anchor: 'pipeline.canvas',
    };
  }

  async function newCommand(
    args: CommandArgs,
    ctx: AgentCommandContext,
  ): Promise<AgentCommandResult> {
    const state = live.current;
    if (!state) return NOT_READY;
    const blocked = editBlocked(state);
    if (blocked) return { ok: false, error: blocked };
    if (state.dirty) return { ok: false, error: DIRTY_BLOCK };
    const nextName = text(args.name, 160) || '我的檢測流程';
    await focusOn(ctx, 'pipeline.new', '新增空白流程');
    const late = lateBlocked(state, ctx);
    if (late) return { ok: false, error: late };
    resetCanvas(nextName);
    return {
      ok: true,
      summary: `建立空白流程「${nextName}」`,
      data: { name: nextName },
      anchor: 'pipeline.canvas',
    };
  }

  async function validateCommand(
    _args: CommandArgs,
    ctx: AgentCommandContext,
  ): Promise<AgentCommandResult> {
    const state = live.current;
    if (!state) return NOT_READY;
    const found = validatePipeline(state.nodes, state.edges);
    setShowValidation(true);
    // Nodes that need attention light up with the reason.
    const flagged = state.nodes.flatMap((node) => {
      const problem = pipelineNodeProblem(node, state.edges);
      return problem ? [{ node, problem }] : [];
    });
    for (const { node, problem } of flagged)
      mark(ctx, node.id, 'targeted', problem);
    if (!found.length)
      setNotice('J.A.R.V.I.S. 檢查完成：流程已連接完整，可以保存流程版本。');
    // Where to look, where to count and what passes are yours to set: each
    // of these nodes is handed to you before the save.
    const yours: PipelineNode[] = [];
    for (const node of state.nodes) {
      const kind = node.data.kind;
      if (kind !== 'detection_roi' && kind !== 'custom_logic') continue;
      const keys = Object.keys(await fieldsFor(node));
      if (keys.some((key) => key !== 'line_id')) yours.push(node);
    }
    // The run points at the issue list (or the canvas) after this returns.
    const anchor = await awaitAnchor(
      found.length ? 'pipeline.validate-issues' : 'pipeline.canvas',
    );
    return {
      ok: true,
      summary: found.length
        ? `檢查發現 ${found.length} 個待修正問題`
        : yours.length
          ? `流程檢查通過，保存前請你設定 ${yours.length} 個節點`
          : '流程檢查通過，可以保存',
      data: {
        ready: found.length === 0,
        chain: pipelineChainText(state.nodes, state.edges),
        ...(found.length ? { issues: found.slice(0, 8) } : {}),
        ...(!found.length && yours.length
          ? {
              set_by_you: yours.map((node) =>
                pipelineNodeRef(state.nodes, node),
              ),
              next: '每個 set_by_you 節點各交棒一次 pipeline.configure（prefill.node），可同一回合依序送出；之後交棒 pipeline.save',
            }
          : {}),
        ...(flagged.length
          ? {
              nodes: Object.fromEntries(
                flagged
                  .slice(0, 8)
                  .map(({ node, problem }) => [
                    pipelineNodeRef(state.nodes, node),
                    problem,
                  ]),
              ),
            }
          : {}),
      },
      anchor,
    };
  }

  async function selectNodeCommand(
    args: CommandArgs,
    ctx: AgentCommandContext,
  ): Promise<AgentCommandResult> {
    const state = live.current;
    if (!state) return NOT_READY;
    // Selecting another node would unmount your open dialog.
    const blocked = dialogBlocked(state);
    if (blocked) return { ok: false, error: blocked };
    const resolved = resolvePipelineNode(state.nodes, args.node);
    if ('error' in resolved) return { ok: false, error: resolved.error };
    const target = resolved.node;
    const title = pipelineNodeTitle(target);
    await ensureInView([target.id]);
    const late = lateBlocked(state, ctx, dialogBlocked);
    if (late) return { ok: false, error: late };
    selectNode(target.id);
    mark(ctx, target.id, 'targeted', '檢視');
    const fields = await fieldsFor(target);
    const model =
      target.data.kind === 'detector' || target.data.kind === 'classifier'
        ? modelLabel(state, target.data)
        : undefined;
    return {
      ok: true,
      summary: `選取「${title}」`,
      data: {
        node: pipelineNodeRef(state.nodes, target),
        kind: target.data.kind,
        ...(target.data.label &&
        target.data.label !== pipelineLabels[target.data.kind]
          ? { label: target.data.label }
          : {}),
        ...(model !== undefined ? { model } : {}),
        ...(target.data.kind === 'custom_logic'
          ? { version: target.data.definition_version ?? null }
          : {}),
        params: compactPipelineValue(target.data.params),
        fields: pipelineFieldHints(fields),
      },
      anchor: `pnode:${target.id}`,
    };
  }

  async function draftCustomNodeCommand(
    args: CommandArgs,
    ctx: AgentCommandContext,
  ): Promise<AgentCommandResult> {
    const state = live.current;
    if (!state) return NOT_READY;
    const blocked = editBlocked(state);
    if (blocked) return { ok: false, error: blocked };
    const request = text(args.request, 1200);
    if (!request) return { ok: false, error: '請描述需要的自訂節點功能。' };
    const editor = state.showEditor ? editorHandle.current : null;
    const editorState = editor?.getState();
    let pending: Promise<CustomNodeDraftOutcome>;
    // The same request again waits for the generation it already started, or
    // gets the result it reached meanwhile while that draft is still shown.
    const previous = draftRun.current;
    const same =
      !!previous &&
      previous.request === request &&
      editor?.session === previous.session;
    let current = previous;
    if (
      same &&
      (editorState?.busy === 'agent' ||
        (!editorState?.busy &&
          previous.outcome?.status === editorState?.status))
    )
      pending = previous.promise;
    else {
      if (editorState?.busy)
        return {
          ok: false,
          error: '自訂節點編輯器正在產生、測試或保存，請稍候再試。',
        };
      // Iterate on an editor the Agent opened; never discard the person's
      // unsaved work in an editor they opened themselves.
      const reuse =
        editor !== null &&
        !state.editingDefinition &&
        Boolean(state.editorAgentPrompt);
      if (editor && !reuse && editorState?.dirty)
        return {
          ok: false,
          error:
            '自訂節點編輯器有你尚未保存的修改；請先保存或關閉編輯器後再產生新節點。',
        };
      let handle = reuse ? editor : null;
      if (!handle) {
        await focusOn(ctx, 'pipeline.create-custom', '新增自訂節點');
        const late = lateBlocked(state, ctx);
        if (late) return { ok: false, error: late };
        const session = state.editorKey + 1;
        openEditor(undefined, undefined, request);
        handle = await waitUntil(() => {
          const value = editorHandle.current;
          return value && value.session === session ? value : null;
        }, 2000);
      }
      if (!handle)
        return { ok: false, error: '自訂節點編輯器沒有開啟，請再試一次。' };
      await nextFrame();
      await focusOn(ctx, 'custom.generate', '產生並測試節點');
      const started = handle.generate(request);
      const run: NonNullable<typeof draftRun.current> = {
        request,
        session: handle.session,
        promise: started,
      };
      draftRun.current = current = run;
      void started.then(
        (outcome) => {
          run.outcome = outcome;
        },
        () => {
          if (draftRun.current === run) draftRun.current = null;
        },
      );
      pending = started;
    }
    const outcome = await raceStep(pending, DRAFT_WAIT_MS, ctx.signal);
    if (outcome === 'aborted')
      return {
        ok: false,
        error: '已停止等待；自訂節點編輯器仍在繼續產生。',
      };
    if (outcome === 'timeout')
      return {
        ok: true,
        summary: '自訂節點仍在產生與測試，J.A.R.V.I.S. 會等它完成',
        data: {
          status: 'generating',
          next: '用相同 request 再呼叫 custom_node.draft 等待結果；passed 之前不要交棒 custom_node.test／custom_node.save',
        },
        anchor: 'custom.generate',
      };
    // Generator tokens are metered once, by the first result that carries them.
    const usage = current?.metered ? {} : generatorUsage(outcome);
    if (current) current.metered = true;
    if (outcome.status === 'failed')
      return {
        ok: false,
        error: outcome.error || '自訂節點產生失敗，請調整需求後再試。',
        data: usage,
      };
    if (outcome.status === 'questions')
      return {
        ok: true,
        summary: `節點產生器需要你補充 ${outcome.questions.length} 個問題`,
        data: { status: 'questions', questions: outcome.questions, ...usage },
        anchor: 'custom.reply',
      };
    return {
      ok: true,
      summary: `產生「${outcome.names[0] ?? '自訂節點'}」並通過測試，等你確認保存`,
      data: { status: 'passed', candidates: outcome.names, ...usage },
      anchor: 'custom.reply',
    };
  }

  const commands: Record<PipelineCommand, CommandImpl> = {
    'pipeline.apply_recipe': applyRecipeCommand,
    'pipeline.add_node': addNodeCommand,
    'pipeline.remove_node': removeNodeCommand,
    'pipeline.connect': connectCommand,
    'pipeline.disconnect': disconnectCommand,
    'pipeline.set_params': setParamsCommand,
    'pipeline.set_model': setModelCommand,
    'pipeline.load': loadCommand,
    'pipeline.new': newCommand,
    'pipeline.validate': validateCommand,
    'pipeline.select_node': selectNodeCommand,
    'custom_node.draft': draftCustomNodeCommand,
  };

  // The run engine already executes each (run, step) at most once: a re-sent
  // step reports its recorded result instead of reaching this handler.
  async function runCommand(
    name: PipelineCommand,
    args: CommandArgs,
    ctx: AgentCommandContext,
  ): Promise<AgentCommandResult> {
    setAgentStep(ctx.describe || '調整應用流程');
    setError('');
    try {
      return await commands[name](args, ctx);
    } catch (reason) {
      return { ok: false, error: errorText(reason) };
    } finally {
      setAgentStep(null);
    }
  }

  async function prepareSave(prefill: Record<string, string>) {
    const state = live.current;
    const proposed = text(prefill.name, 160);
    if (state && proposed && proposed !== state.name) {
      // The suggested name is J.A.R.V.I.S.'s edit too: 復原 keeps covering
      // the draft (and restores its name) after the rename.
      const before = draftOf(state);
      setName(proposed);
      setDirty(true);
      state.name = proposed;
      state.dirty = true;
      rememberAgentEdit(before);
    }
    // Problems show up front, before the person presses save.
    setShowValidation(true);
    await nextFrame();
    revealAnchor('pipeline.save');
    return 'pipeline.save';
  }

  // You set the node's region, line or thresholds yourself: its settings are
  // shown and the first one is pointed at.
  async function prepareConfigure(prefill: Record<string, string>) {
    const state = live.current;
    const resolved = state
      ? resolvePipelineNode(state.nodes, prefill.node)
      : null;
    if (!resolved || 'error' in resolved) return null;
    await ensureInView([resolved.node.id]);
    selectNode(resolved.node.id);
    await nextFrame();
    // Pictures and many fields open in 開啟節點操作; the rest sit in the panel.
    const anchor = await waitUntil(
      () =>
        document.querySelector(
          '[data-agent-anchor="pipeline.node-dialog.open"]',
        )
          ? 'pipeline.node-dialog.open'
          : document
              .querySelector('[data-agent-anchor^="pipeline.param."]')
              ?.getAttribute('data-agent-anchor'),
      1500,
    );
    const target = anchor ?? `pnode:${resolved.node.id}`;
    revealAnchor(target);
    return target;
  }

  async function prepareCustom(anchor: 'custom.test' | 'custom.save') {
    const state = live.current;
    if (state && !state.showEditor) {
      const session = state.editorKey + 1;
      const node = state.nodes.find((item) => item.id === state.selectedId);
      if (node?.data.kind === 'custom_logic' && node.data.definition_id)
        openEditor(await definitionFor(node), node.id);
      else openEditor();
      await waitUntil(
        () =>
          editorHandle.current?.session === session
            ? editorHandle.current
            : null,
        2000,
      );
    }
    await nextFrame();
    revealAnchor(anchor);
    return anchor;
  }

  function viewFacts(): Record<string, unknown> | null {
    const state = live.current;
    if (!state) return null;
    const editor = state.showEditor
      ? editorHandle.current?.getState()
      : undefined;
    // The node you are editing in 開啟節點操作 (its dialog's node is selected).
    const editing = state.nodeDialog
      ? state.nodes.find((node) => node.id === state.selectedId)
      : undefined;
    return {
      name: state.name,
      dirty: state.dirty,
      saved: Boolean(state.loadedId),
      nodes: state.nodes.map((node) => describeNode(state, node)),
      ...graphFacts(state),
      ...(editing
        ? { editing_node: pipelineNodeRef(state.nodes, editing) }
        : {}),
      ...(editor
        ? {
            custom_editor: {
              status: editor.status,
              name: editor.name || null,
              unsaved: editor.dirty,
            },
          }
        : {}),
    };
  }

  useLayoutEffect(() => {
    const snapshot: LiveCanvas = {
      project,
      active,
      disabled,
      busy,
      nodes,
      edges,
      name,
      dirty,
      loadedId,
      selectedId,
      definitions,
      pipelines,
      artifacts,
      versions,
      showEditor,
      editorKey,
      editorAgentPrompt,
      editingDefinition,
      nodeDialog: dialogNodeId !== null,
    };
    if (live.current) Object.assign(live.current, snapshot);
    else live.current = snapshot;
    actions.current = {
      run: runCommand,
      loadRequested: (id) => void load(id),
      prepareSave,
      prepareConfigure,
      prepareCustom,
      view: viewFacts,
    };
  });

  // Register once; every entry point forwards to the latest render's code.
  useEffect(() => {
    const handlers: Record<string, AgentCommandHandler> = {};
    for (const name of PIPELINE_COMMANDS)
      handlers[name] = (args, ctx) =>
        actions.current ? actions.current.run(name, args, ctx) : NOT_READY;
    const unregister = [
      registerAgentCommands('pipeline', handlers),
      registerAgentViewProvider('pipeline', () => {
        const facts = actions.current?.view();
        return facts ? { pipeline: facts } : {};
      }),
      registerHandoffPreparer('pipeline.save', (prefill) =>
        actions.current ? actions.current.prepareSave(prefill) : null,
      ),
      registerHandoffPreparer('pipeline.configure', (prefill) =>
        actions.current ? actions.current.prepareConfigure(prefill) : null,
      ),
      registerHandoffPreparer('custom_node.test', () =>
        actions.current ? actions.current.prepareCustom('custom.test') : null,
      ),
      registerHandoffPreparer('custom_node.save', () =>
        actions.current ? actions.current.prepareCustom('custom.save') : null,
      ),
    ];
    return () => unregister.forEach((off) => off());
  }, []);

  const schemaFields =
    definition?.params_schema.properties ??
    pipelineBuiltinSchemas[selected?.data.kind ?? 'input'] ??
    {};
  // Unset, a bound version's own calibrated confidence applies (the node may
  // only tighten it): show that value instead of the generic default.
  const versionConfidence = selected?.data.version_id
    ? versions.find((item) => item.id === selected.data.version_id)?.rules
        ?.confidence
    : undefined;
  const fields =
    schemaFields.confidence && typeof versionConfidence === 'number'
      ? {
          ...schemaFields,
          confidence: {
            ...schemaFields.confidence,
            default: versionConfidence,
          },
        }
      : schemaFields;
  const classificationRules =
    selected?.data.kind === 'custom_logic' &&
    fields.routes?.type === 'object' &&
    fields.thresholds?.type === 'object' &&
    fields.default_threshold?.type === 'number';
  const classifierId = selected
    ? upstreamClassifierId(nodes, edges, selected.id)
    : undefined;
  const modelClasses = artifacts.find(
    (artifact) =>
      artifact.id === classifierId && artifact.method === 'classifier',
  )?.metadata.class_names;
  const classNames = Array.isArray(modelClasses)
    ? modelClasses.filter((name): name is string => typeof name === 'string')
    : [];
  const complexSettings =
    selected?.data.kind === 'detection_roi' ||
    classificationRules ||
    Object.keys(fields).length >= 4 ||
    Object.values(fields).some(
      (schema) =>
        schema.type === 'line' ||
        schema.format === 'line' ||
        schema.type === 'object' ||
        schema.type === 'array',
    );
  const upstreamRoi = selected
    ? upstreamDetectionRoi(nodes, edges, selected.id)
    : undefined;
  // The dialog unmounts with its node (another selection, a new draft).
  const dialogNode = selected && complexSettings ? selected.id : null;
  if (dialogNodeId !== null && dialogNodeId !== dialogNode)
    setDialogNodeId(null);
  // Leaving the node ends its highlight, so coming back never replays it.
  if (agentFlash && agentFlash.nodeId !== selected?.id) setAgentFlash(null);
  const selectedFlash =
    agentFlash && agentFlash.nodeId === selected?.id ? agentFlash : null;

  return (
    <section
      className="cf-workbench cf-application"
      aria-label="自由組合檢測流程"
    >
      <header className="cf-toolbar cf-application-toolbar">
        <h2>應用流程</h2>
        <div className="cf-row cf-wrap">
          <label className="cf-inline-label">
            流程名稱
            <input
              value={name}
              onChange={(event) => {
                setName(event.target.value);
                setDirty(true);
              }}
              disabled={locked}
              data-agent-anchor="pipeline.name"
            />
          </label>
          <StudioButton
            type="button"
            className="primary"
            onClick={() => void save()}
            busy={busy === 'save'}
            disabled={locked || !name.trim()}
            data-agent-anchor="pipeline.save"
          >
            <Save size={15} /> 保存流程版本
          </StudioButton>
        </div>
        <div className="cf-row cf-wrap">
          <label className="cf-inline-label">
            已保存流程
            <select
              value={selectedPipelineId}
              disabled={locked}
              onChange={(event) => {
                if (event.target.value === '__new__') {
                  if (!newBlankPipeline())
                    event.currentTarget.value = selectedPipelineId;
                } else setSelectedPipelineId(event.target.value);
              }}
              data-agent-anchor="pipeline.select"
            >
              <option value="">選擇流程版本</option>
              <option value="__new__">新增空白流程</option>
              {pipelines.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name} · v{item.version}
                </option>
              ))}
            </select>
          </label>
          <StudioButton
            type="button"
            onClick={() => void load(selectedPipelineId)}
            busy={busy === 'load'}
            disabled={locked || !selectedPipelineId}
            data-agent-anchor="pipeline.load"
          >
            <Pencil size={15} /> 修改流程
          </StudioButton>
          <StudioButton
            type="button"
            onClick={newBlankPipeline}
            disabled={locked}
            data-agent-anchor="pipeline.new"
          >
            <FilePlus size={15} /> 新增空白流程
          </StudioButton>
          <StudioButton
            type="button"
            className="danger-quiet"
            onClick={() => void deleteSelectedPipeline()}
            busy={busy === 'delete'}
            disabled={locked || !selectedPipelineId}
            data-agent-anchor="pipeline.delete"
          >
            <Trash2 size={15} /> 刪除流程
          </StudioButton>
          {(dirty ||
            (selectedPipelineId && selectedPipelineId !== loadedId)) && (
            <span className="cf-hint">{dirty ? '尚未保存' : '尚未載入'}</span>
          )}
        </div>
        {(agentStep || undoAvailable) && (
          <div
            className="cf-agent-presence"
            data-state={agentStep ? 'working' : 'done'}
          >
            <span className="cf-agent-presence-mark" aria-hidden>
              <Sparkles size={13} />
            </span>
            <output aria-live="polite">
              {agentStep
                ? `J.A.R.V.I.S. · ${agentStep}`
                : `J.A.R.V.I.S. 已修改這份草稿（${agentUndo?.count ?? 1} 步）${dirty ? '，尚未保存' : ''}`}
            </output>
            {!agentStep && undoAvailable && (
              <StudioButton
                type="button"
                className="cf-agent-undo"
                disabled={locked}
                onClick={undoAgentEdits}
                aria-label="復原 J.A.R.V.I.S. 對這份草稿的修改"
                data-agent-anchor="pipeline.undo-agent"
              >
                <Undo2 size={13} /> 復原
              </StudioButton>
            )}
          </div>
        )}
      </header>
      {error && (
        <p className="cf-error" role="alert">
          {error}
        </p>
      )}
      {showValidation && issues.length > 0 && (
        <div
          className="cf-error"
          role="alert"
          data-agent-anchor="pipeline.validate-issues"
        >
          <strong>流程尚未連接完成</strong>
          <ul>
            {issues.map((issue) => (
              <li key={issue}>{issue}</li>
            ))}
          </ul>
        </div>
      )}
      <ResizableWorkspace className="cf-builder">
        <aside className="cf-library" aria-label="檢測節點庫">
          <PanelResizeHandle side="left" label="應用節點庫" />
          <div className="cf-pane-body">
            <button
              type="button"
              disabled={locked}
              onClick={() => void refreshLibrary()}
            >
              更新節點與模型清單
            </button>
            <h3>內建節點</h3>
            {builtinKinds.map((kind) => (
              <HelpTip
                key={kind}
                title={pipelineLabels[kind]}
                description={pipelineDescriptions[kind]}
                className="cf-library-help"
              >
                <button
                  type="button"
                  className="cf-library-item"
                  disabled={locked}
                  onClick={() => addNode(kind)}
                  data-agent-anchor={`pipeline.palette.${kind}`}
                >
                  <Plus size={14} />
                  <span>{pipelineLabels[kind]}</span>
                </button>
              </HelpTip>
            ))}
            <h3 data-agent-anchor="pipeline.palette.custom_logic">自訂節點</h3>
            <button
              type="button"
              className="cf-create-node"
              disabled={locked}
              onClick={() => openEditor()}
              data-agent-anchor="pipeline.create-custom"
            >
              <Code2 size={16} />
              <span>新增自訂節點</span>
            </button>
            {definitions
              .filter(
                (item, index, all) =>
                  all.findIndex(
                    (other) =>
                      other.id === item.id && other.version === item.version,
                  ) === index,
              )
              .map((item) => (
                <HelpTip
                  key={`${item.id}-${item.version}`}
                  title={`${item.name} · v${item.version}`}
                  description={item.description}
                  className="cf-library-help"
                >
                  <button
                    type="button"
                    className="cf-library-item"
                    disabled={locked}
                    onClick={() => addNode('custom_logic', item)}
                    data-agent-anchor={`pipeline.palette.custom.${item.id}@${item.version}`}
                  >
                    <Plus size={14} />
                    <span>{item.name}</span>
                    <small>v{item.version}</small>
                  </button>
                </HelpTip>
              ))}
          </div>
        </aside>
        <div
          ref={canvasRef}
          className="cf-canvas"
          aria-label="檢測流程連線畫布"
          aria-busy={agentStep ? true : undefined}
          data-agent-anchor="pipeline.canvas"
          data-agent-working={agentStep ? 'true' : undefined}
        >
          <ReactFlow<PipelineNode>
            proOptions={{ hideAttribution: true }}
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            edgeTypes={edgeTypes}
            onNodesChange={(changes) => {
              if (!locked) {
                setNodes((current) => applyNodeChanges(changes, current));
                if (
                  changes.some(
                    (change) =>
                      change.type !== 'select' && change.type !== 'dimensions',
                  )
                )
                  setDirty(true);
              }
            }}
            onEdgesChange={(changes) => {
              if (!locked) {
                setEdges((current) => applyEdgeChanges(changes, current));
                if (changes.some((change) => change.type !== 'select'))
                  setDirty(true);
              }
            }}
            onConnect={connect}
            onNodeClick={(_, node) => setSelectedId(node.id)}
            onPaneClick={() => setSelectedId(null)}
            nodesDraggable={!locked}
            nodesConnectable={!locked}
            edgesReconnectable={false}
            deleteKeyCode={locked ? null : ['Backspace', 'Delete']}
            fitView
            minZoom={0.2}
            maxZoom={1.6}
            defaultEdgeOptions={defaultEdgeOptions}
          >
            <Background gap={24} />
            <Controls />
          </ReactFlow>
          {!nodes.length && (
            <div className="cf-canvas-empty">
              <Plus size={24} />
              <strong>開始建立你的流程</strong>
            </div>
          )}
          {/* Floats over the canvas so the graph never shifts when a notice
              comes or goes; the live region stays mounted to announce each. */}
          <output className="cf-canvas-notice" aria-live="polite">
            {notice && (
              <span key={notice} className="cf-success">
                {notice}
              </span>
            )}
          </output>
        </div>
        <aside
          ref={inspectorRef}
          className="cf-inspector"
          aria-label="節點設定"
          data-agent-anchor="pipeline.inspector"
          data-node-id={selected?.id}
        >
          <PanelResizeHandle side="right" label="應用節點設定" />
          <div className="cf-pane-body">
            {!selected ? (
              <h3>節點設定</h3>
            ) : (
              <>
                <h3>
                  {definition?.name ?? pipelineLabels[selected.data.kind]}
                </h3>
                <fieldset disabled={locked} className="cf-fields">
                  <label>
                    顯示名稱
                    <input
                      value={selected.data.label ?? ''}
                      onChange={(event) =>
                        patchSelected({ label: event.target.value })
                      }
                    />
                  </label>
                  {['detector', 'classifier'].includes(selected.data.kind) && (
                    <label>
                      使用的檢測版本
                      <select
                        data-agent-anchor="pipeline.model-select"
                        value={
                          selected.data.version_id
                            ? `version:${selected.data.version_id}`
                            : selected.data.artifact_id
                              ? `artifact:${selected.data.artifact_id}`
                              : ''
                        }
                        onChange={(event) => {
                          const [type, id] = event.target.value.split(':');
                          const params = { ...selected.data.params };
                          if (type === 'version') {
                            delete params.confidence;
                            delete params.iou;
                          }
                          patchSelected(
                            type === 'version'
                              ? {
                                  version_id: id,
                                  params,
                                  artifact_id: versions.find((v) => v.id === id)
                                    ?.artifact_id,
                                }
                              : {
                                  version_id: undefined,
                                  artifact_id: id || undefined,
                                },
                          );
                        }}
                      >
                        <option value="">選擇已保存的檢測版本</option>
                        <optgroup label="已保存版本（建議）">
                          {versions
                            .filter((v) => v.method === selected.data.kind)
                            // Names published twice before they had to be
                            // unique add the id prefix 管理版本 shows.
                            .map((v, _index, same) => (
                              <option
                                key={v.id}
                                value={`version:${v.id}`}
                                disabled={!v.valid}
                              >
                                {v.name}
                                {same.some(
                                  (other) =>
                                    other.id !== v.id &&
                                    other.name.trim() === v.name.trim(),
                                )
                                  ? ` · ${v.id.slice(0, 8)}`
                                  : ''}
                                {!v.valid ? '（不可用）' : ''}
                              </option>
                            ))}
                        </optgroup>
                        <optgroup label="進階：未發布的模型產物">
                          {artifacts
                            .filter(
                              (artifact) =>
                                artifact.method === selected.data.kind,
                            )
                            .map((artifact) => (
                              <option
                                key={artifact.id}
                                value={`artifact:${artifact.id}`}
                                disabled={artifact.status !== 'ready'}
                              >
                                {typeof artifact.metadata.name === 'string'
                                  ? artifact.metadata.name
                                  : `${artifact.method === 'classifier' ? '分類' : '偵測'}訓練模型 · ${new Date(artifact.created * 1000).toLocaleString()}`}
                                {artifact.status !== 'ready'
                                  ? '（不可用）'
                                  : ''}
                              </option>
                            ))}
                        </optgroup>
                      </select>
                    </label>
                  )}
                  {selected.data.kind === 'custom_logic' && (
                    <button
                      type="button"
                      onClick={() => void editSelectedDefinition()}
                      data-agent-anchor="pipeline.edit-custom"
                    >
                      <Bot size={14} /> 讓 J.A.R.V.I.S. 修改功能
                    </button>
                  )}
                  {complexSettings ? (
                    <ApplicationNodeOperationDialog
                      key={selected.id}
                      node={selected}
                      fields={fields}
                      project={project}
                      initialImageId={imageId}
                      classificationRules={classificationRules}
                      classNames={classNames}
                      upstreamRoi={upstreamRoi}
                      disabled={locked}
                      flash={selectedFlash}
                      onApply={(params, selectedImageId) => {
                        patchSelected({ params });
                        setImageId(selectedImageId);
                        notifyAgentHandoff('pipeline.configure', {
                          node: selected.id,
                        });
                      }}
                      onOpenChange={(open) => {
                        setDialogNodeId(open ? selected.id : null);
                        if (live.current) live.current.nodeDialog = open;
                      }}
                    />
                  ) : (
                    <ApplicationParameterFields
                      node={selected}
                      fields={fields}
                      params={selected.data.params}
                      onChange={(params) => patchSelected({ params })}
                      classificationRules={false}
                      classNames={classNames}
                      image={referenceImage}
                      upstreamRoi={upstreamRoi}
                      disabled={locked}
                      flash={selectedFlash}
                    />
                  )}
                  <button
                    type="button"
                    className="cf-danger"
                    data-agent-anchor="pipeline.delete-node"
                    onClick={() => {
                      setNodes((current) =>
                        current.filter((node) => node.id !== selected.id),
                      );
                      setEdges((current) =>
                        current.filter(
                          (edge) =>
                            edge.source !== selected.id &&
                            edge.target !== selected.id,
                        ),
                      );
                      setSelectedId(null);
                      setDirty(true);
                    }}
                  >
                    <Trash2 size={14} /> 刪除此節點
                  </button>
                </fieldset>
              </>
            )}
            <div className="cf-preview-controls">
              <h3>參考影像／單張試跑</h3>
              <label>
                專案影像
                <select
                  value={imageId}
                  onChange={(event) => setImageId(event.target.value)}
                >
                  <option value="">選擇影像</option>
                  {project.images.map((image) => (
                    <option key={image.id} value={image.id}>
                      {image.name}
                    </option>
                  ))}
                </select>
              </label>
              <StudioButton
                type="button"
                onClick={() => void runPreview()}
                busy={busy === 'preview'}
                disabled={locked || !loadedId || dirty || !imageId}
                data-agent-anchor="pipeline.preview"
              >
                <Play size={14} /> 試跑已保存版本
              </StudioButton>
              {preview && (
                <details>
                  <summary>試跑資料（進階）</summary>
                  <pre>{json(preview)}</pre>
                </details>
              )}
            </div>
          </div>
        </aside>
      </ResizableWorkspace>
      {showEditor && (
        <CustomNodeEditor
          key={editorKey}
          ref={editorHandle}
          session={editorKey}
          projectId={project.id}
          initialDefinition={editingDefinition}
          initialAgentPrompt={editorAgentPrompt}
          currentFlow={{ name, nodes, edges }}
          upstreamSample={preview as unknown as JsonObject | undefined}
          onClose={() => setShowEditor(false)}
          onCandidateBatchReplaced={() => {
            if (!editorAgentPrompt) return;
            setNotice(
              '已重新生成自訂節點候選。先前保存的節點仍在畫布，請確認是否需要保留。',
            );
          }}
          onSaved={(saved, saveMode, handoffComplete) => {
            setDefinitions((current) => [
              saved,
              ...current.filter(
                (item) =>
                  item.id !== saved.id || item.version !== saved.version,
              ),
            ]);
            let nodeId: string;
            if (editingNodeId && saveMode === 'replace') {
              const target = editingNodeId;
              commitGraph({
                nodes: (current) =>
                  current.map((node) =>
                    node.id === target
                      ? {
                          ...node,
                          data: {
                            ...node.data,
                            label: saved.name,
                            definition_id: saved.id,
                            definition_version: saved.version,
                            params: reconcileParams(
                              saved.params_schema,
                              node.data.params,
                            ),
                          },
                        }
                      : node,
                  ),
              });
              nodeId = target;
            } else nodeId = addNode('custom_logic', saved).id;
            setNotice(
              `已加入「${saved.name}」v${saved.version}，請在畫布連接節點。`,
            );
            if (editorAgentPrompt && saved.id && saved.version) {
              if (handoffComplete) {
                setEditorAgentPrompt('');
                setShowEditor(false);
              }
            }
            // The person saved the node: a waiting Agent step continues and
            // learns which canvas node now uses it.
            const state = live.current;
            const placed = state?.nodes.find((node) => node.id === nodeId);
            notifyAgentHandoff('custom_node.save', {
              definition_id: saved.id,
              definition_version: saved.version,
              name: saved.name,
              ...(state && placed
                ? { node: pipelineNodeRef(state.nodes, placed) }
                : {}),
            });
          }}
        />
      )}
    </section>
  );
}

export default function PipelineWorkbench(props: PipelineWorkbenchProps) {
  return (
    <ReactFlowProvider key={props.project.id}>
      <PipelineCanvas {...props} />
    </ReactFlowProvider>
  );
}
