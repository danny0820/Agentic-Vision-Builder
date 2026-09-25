'use client';

import { useEffect, useRef, useState } from 'react';
import {
  ReactFlow,
  ReactFlowProvider,
  Background,
  Controls,
  Handle,
  Position,
  addEdge,
  applyNodeChanges,
  applyEdgeChanges,
  useReactFlow,
  useNodesInitialized,
  type Connection,
  type Edge,
  type NodeProps,
} from '@xyflow/react';
import { Bot, Code2, Plus, Save, Trash2, Play } from 'lucide-react';
import { api, type Project, type TrainingArtifact } from '@/lib/inspection';
import {
  errorText,
  isLine,
  isDetectionRoi,
  pipelineDescriptions,
  pipelineLabels,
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
import StudioButton from '@/components/studio-button';
import ApplicationChat, {
  applicationContext,
} from '@/components/application-chat';
import ResizableWorkspace, {
  PanelResizeHandle,
} from '@/components/resizable-workspace';
import CustomNodeEditor from '@/components/custom-node-editor';
import LineParameterEditor from '@/components/line-parameter-editor';
import DetectionRoiEditor from '@/components/detection-roi-editor';
import StructuredParameterField from '@/components/structured-parameter-field';
import ClassificationRuleFields from '@/components/classification-rule-fields';
import type { AgentApplicationPlan, ApplicationDraft } from '@/lib/agent';

type PipelineWorkbenchProps = {
  project: Project;
  disabled?: boolean;
  active?: boolean;
  openCustomEditorSignal?: number;
  applicationPlan?: AgentApplicationPlan | null;
  onDraftChange?: (draft: ApplicationDraft) => void;
};

function PipelineNodeView({ data, selected }: NodeProps<PipelineNode>) {
  return (
    <div
      className={`cf-node ${selected ? 'selected' : ''} ${data.kind === 'custom_logic' ? 'custom' : ''}`}
    >
      {data.kind !== 'input' && (
        <Handle type="target" position={Position.Left} />
      )}
      <small>{data.kind === 'custom_logic' ? '自訂功能' : '內建節點'}</small>
      <strong>{data.label ?? pipelineLabels[data.kind]}</strong>
      <span>
        {data.kind === 'custom_logic'
          ? `版本 ${data.definition_version ?? '—'}`
          : pipelineDescriptions[data.kind]}
      </span>
      {data.kind !== 'result' && (
        <Handle type="source" position={Position.Right} />
      )}
    </div>
  );
}
const nodeTypes = { pipeline: PipelineNodeView };
const builtinKinds = Object.keys(pipelineLabels).filter(
  (kind) => kind !== 'custom_logic',
) as PipelineKind[];
const json = (value: unknown) => JSON.stringify(value, null, 2);
const builtinSchemas: Partial<
  Record<PipelineKind, Record<string, ParameterSchema>>
> = {
  detection_roi: {
    roi: {
      type: 'object',
      format: 'detection_roi',
      title: '檢測區域',
      default: { x: 0, y: 0, w: 1, h: 1 },
    },
  },
  detector: {
    confidence: {
      type: 'number',
      title: '最低信心',
      default: 0.25,
      minimum: 0,
      maximum: 1,
    },
    iou: {
      type: 'number',
      title: '重疊框抑制 IoU',
      default: 0.7,
      minimum: 0,
      maximum: 1,
    },
  },
  tracker: {
    iou_threshold: {
      type: 'number',
      title: '配對 IoU 門檻',
      default: 0.1,
      minimum: 0,
      maximum: 1,
    },
    max_missed: {
      type: 'integer',
      title: '保留遺失影格數',
      default: 8,
      minimum: 1,
    },
    max_distance: {
      type: 'number',
      title: '最大配對距離（原圖對角線比例）',
      default: 0.15,
      minimum: 0,
      maximum: 1,
    },
  },
  object_crop: {
    padding: {
      type: 'number',
      title: '邊界留白比例',
      default: 0,
      minimum: 0,
      maximum: 1,
    },
  },
  preprocess: {
    size: {
      type: 'integer',
      title: '前處理縮放尺寸',
      default: 224,
      minimum: 32,
    },
  },
};

function PipelineCanvas({
  project,
  disabled = false,
  active = true,
  openCustomEditorSignal = 0,
  applicationPlan,
  onDraftChange,
}: PipelineWorkbenchProps) {
  const [nodes, setNodes] = useState<PipelineNode[]>([]);
  const [edges, setEdges] = useState<Edge[]>([]);
  const [name, setName] = useState('我的檢測流程');
  const [definitions, setDefinitions] = useState<CustomDefinition[]>([]);
  const [pipelines, setPipelines] = useState<Pipeline[]>([]);
  const [artifacts, setArtifacts] = useState<TrainingArtifact[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [loadedId, setLoadedId] = useState('');
  const [dirty, setDirty] = useState(false);
  const [showEditor, setShowEditor] = useState(false);
  const [editingDefinition, setEditingDefinition] = useState<
    CustomDefinition | undefined
  >();
  const [editingNodeId, setEditingNodeId] = useState<string | null>(null);
  const [editorKey, setEditorKey] = useState(0);
  const [lastEditorSignal, setLastEditorSignal] = useState(0);
  const [imageId, setImageId] = useState(project.images[0]?.id ?? '');
  const [preview, setPreview] = useState<FramePayload | null>(null);
  const [busy, setBusy] = useState<'save' | 'preview' | 'load' | null>(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [agentUndo, setAgentUndo] = useState<{
    draft: ApplicationDraft;
    applied: string;
  } | null>(null);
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
  const appliedPlanId = useRef<string | null>(null);
  const pendingFit = useRef(false);
  const { fitView } = useReactFlow();
  const nodesInitialized = useNodesInitialized();

  useEffect(() => {
    if (
      !applicationPlan ||
      applicationPlan.project_id !== project.id ||
      appliedPlanId.current === applicationPlan.id
    )
      return;
    appliedPlanId.current = applicationPlan.id;
    pendingFit.current = true;
    setNodes(
      applicationPlan.nodes.map((node) => ({ ...node, type: 'pipeline' })),
    );
    setEdges(applicationPlan.edges);
    setName(applicationPlan.name);
    setLoadedId('');
    setSelectedId(null);
    setDirty(true);
    setPreview(null);
    setShowValidation(!applicationPlan.ready);
    setError('');
    setNotice('已載入 Agent 建議，可調整節點、模型與參數，再保存流程版本。');
  }, [applicationPlan, project.id]);

  useEffect(() => {
    if (!active || !nodesInitialized || !pendingFit.current) return;
    const frame = requestAnimationFrame(() => {
      pendingFit.current = false;
      void fitView({ padding: 0.2 });
    });
    return () => cancelAnimationFrame(frame);
  }, [active, nodesInitialized, nodes, fitView]);

  useEffect(() => {
    onDraftChange?.({ project_id: project.id, name, nodes, edges });
  }, [project.id, name, nodes, edges, onDraftChange]);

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
    ]).then(([custom, saved, models]) => {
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
      if (saved.status === 'fulfilled') setPipelines(saved.value);
      if (models.status === 'fulfilled') setArtifacts(models.value);
      const failures = [custom, saved, models].filter(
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
  }, [project.id, active]);

  if (openCustomEditorSignal !== lastEditorSignal) {
    setLastEditorSignal(openCustomEditorSignal);
    setEditingDefinition(undefined);
    setEditingNodeId(null);
    setShowEditor(true);
    setEditorKey(editorKey + 1);
  }

  function addNode(kind: PipelineKind, custom?: CustomDefinition) {
    const node: PipelineNode = {
      id: crypto.randomUUID(),
      type: 'pipeline',
      position: {
        x: 100 + (nodes.length % 3) * 260,
        y: 100 + Math.floor(nodes.length / 3) * 150,
      },
      data: {
        kind,
        label: custom?.name ?? pipelineLabels[kind],
        params: schemaDefaults(
          custom?.params_schema ?? { properties: builtinSchemas[kind] },
        ),
        ...(custom
          ? { definition_id: custom.id, definition_version: custom.version }
          : {}),
      },
    };
    setNodes((current) => [
      ...current.map((item) => ({ ...item, selected: false })),
      { ...node, selected: true },
    ]);
    setSelectedId(node.id);
    setDirty(true);
    setNotice('');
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

  function openEditor(custom?: CustomDefinition, nodeId?: string) {
    setEditingDefinition(custom);
    setEditingNodeId(nodeId ?? null);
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

  async function load(id: string) {
    if (!id) return;
    setBusy('load');
    setError('');
    try {
      const saved = await api<Pipeline>(
        `/projects/${project.id}/pipelines/${id}`,
      );
      setNodes(saved.nodes.map((node) => ({ ...node, type: 'pipeline' })));
      setEdges(saved.edges);
      setName(saved.name);
      setLoadedId(saved.id);
      setDirty(false);
      setSelectedId(null);
      setPreview(null);
      setNotice('已載入保存版本。修改後可另存新版本。');
      const missing = saved.nodes.filter(
        (node) =>
          node.data.kind === 'custom_logic' &&
          !definitions.some(
            (item) =>
              item.id === node.data.definition_id &&
              item.version === node.data.definition_version,
          ),
      );
      const fetched = await Promise.allSettled(
        missing.map((node) =>
          api<CustomDefinition>(
            `/custom-nodes/${node.data.definition_id}/versions/${node.data.definition_version}`,
          ),
        ),
      );
      setDefinitions((current) => [
        ...current,
        ...fetched.flatMap((result) =>
          result.status === 'fulfilled' ? [result.value] : [],
        ),
      ]);
      const failure = fetched.find((result) => result.status === 'rejected');
      if (failure?.status === 'rejected') setError(errorText(failure.reason));
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
    }
  }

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
      setLoadedId(saved.id);
      setDirty(false);
      setNotice(
        `已保存「${saved.name}」v${saved.version}，可到 Real-time 載入。`,
      );
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
    }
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

  const fields =
    definition?.params_schema.properties ??
    builtinSchemas[selected?.data.kind ?? 'input'] ??
    {};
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
            />
          </label>
          <StudioButton
            type="button"
            className="primary"
            onClick={() => void save()}
            busy={busy === 'save'}
            disabled={locked || !name.trim()}
          >
            <Save size={15} /> 保存流程版本
          </StudioButton>
        </div>
        <div className="cf-row cf-wrap">
          <label className="cf-inline-label">
            已保存流程
            <select
              value={loadedId}
              disabled={locked}
              onChange={(event) => void load(event.target.value)}
            >
              <option value="">選擇流程版本</option>
              {pipelines.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name} · v{item.version}
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            disabled={locked}
            onClick={() => {
              setNodes([]);
              setEdges([]);
              setLoadedId('');
              setSelectedId(null);
              setDirty(false);
              setName('我的檢測流程');
              setPreview(null);
              setShowValidation(false);
            }}
          >
            新增空白流程
          </button>
          <span className="cf-hint">
            {dirty
              ? '有未保存的修改'
              : loadedId
                ? '已保存版本'
                : '空白畫布，自行加入節點'}
          </span>
        </div>
        {agentUndo &&
          agentUndo.applied ===
            applicationContext({
              project_id: project.id,
              name,
              nodes,
              edges,
            }) && (
            <StudioButton
              type="button"
              disabled={locked}
              onClick={() => {
                setNodes(agentUndo.draft.nodes);
                setEdges(agentUndo.draft.edges);
                setName(agentUndo.draft.name);
                setSelectedId(null);
                setLoadedId('');
                setDirty(true);
                setPreview(null);
                pendingFit.current = true;
                setAgentUndo(null);
                setNotice('已復原上次 Agent 修改，請檢查後保存流程版本。');
              }}
            >
              復原上次 Agent 修改
            </StudioButton>
          )}
      </header>
      {error && (
        <p className="cf-error" role="alert">
          {error}
        </p>
      )}
      {notice && <output className="cf-success">{notice}</output>}
      {showValidation && issues.length > 0 && (
        <div className="cf-error" role="alert">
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
              <button
                type="button"
                key={kind}
                disabled={locked}
                onClick={() => addNode(kind)}
                title={pipelineDescriptions[kind]}
              >
                <Plus size={14} />
                <span>
                  {pipelineLabels[kind]}
                  <small>{pipelineDescriptions[kind]}</small>
                </span>
              </button>
            ))}
            <h3>自訂節點</h3>
            <button
              type="button"
              className="cf-create-node"
              disabled={locked}
              onClick={() => openEditor()}
            >
              <Code2 size={16} />
              <span>
                新增自訂節點<small>描述需求，讓 Agent 建立功能</small>
              </span>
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
                <button
                  type="button"
                  key={`${item.id}-${item.version}`}
                  disabled={locked}
                  onClick={() => addNode('custom_logic', item)}
                >
                  <Plus size={14} />
                  <span>
                    {item.name}
                    <small>
                      v{item.version} · {item.description}
                    </small>
                  </span>
                </button>
              ))}
            {!definitions.length && (
              <p className="cf-hint">
                建立的功能會出現在這裡，可重複加入流程使用。
              </p>
            )}
          </div>
        </aside>
        <div className="cf-canvas" aria-label="檢測流程連線畫布">
          <ReactFlow<PipelineNode>
            proOptions={{ hideAttribution: true }}
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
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
            defaultEdgeOptions={{ type: 'smoothstep' }}
          >
            <Background gap={24} />
            <Controls />
          </ReactFlow>
          {!nodes.length && (
            <div className="cf-canvas-empty">
              <Plus size={24} />
              <strong>開始建立你的流程</strong>
              <p>點選左側節點加入畫布，再拖曳兩個接點建立連線。</p>
            </div>
          )}
        </div>
        <aside className="cf-inspector" aria-label="節點設定">
          <PanelResizeHandle side="right" label="應用節點設定" />
          <div className="cf-pane-body">
            {!selected ? (
              <>
                <h3>節點設定</h3>
                <p className="cf-hint">
                  點選畫布節點，調整設定或讓 Agent 修改功能。
                </p>
              </>
            ) : (
              <>
                <h3>
                  {definition?.name ?? pipelineLabels[selected.data.kind]}
                </h3>
                <p className="cf-hint">
                  {definition?.description ??
                    pipelineDescriptions[selected.data.kind]}
                </p>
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
                      綁定模型
                      <select
                        value={selected.data.artifact_id ?? ''}
                        onChange={(event) =>
                          patchSelected({ artifact_id: event.target.value })
                        }
                      >
                        <option value="">選擇已訓練／匯入的模型</option>
                        {artifacts
                          .filter(
                            (artifact) =>
                              artifact.method === selected.data.kind,
                          )
                          .map((artifact) => (
                            <option
                              key={artifact.id}
                              value={artifact.id}
                              disabled={artifact.status !== 'ready'}
                            >
                              {typeof artifact.metadata.name === 'string'
                                ? artifact.metadata.name
                                : artifact.id.slice(0, 10)}
                              {artifact.status !== 'ready' ? '（不可用）' : ''}
                            </option>
                          ))}
                      </select>
                      <small>
                        每個模型節點獨立綁定。使用現有訓練／匯入功能準備模型。
                      </small>
                    </label>
                  )}
                  {selected.data.kind === 'custom_logic' && (
                    <button
                      type="button"
                      onClick={() => void editSelectedDefinition()}
                    >
                      <Bot size={14} /> 讓 Agent 修改功能
                    </button>
                  )}
                  {classificationRules && (
                    <ClassificationRuleFields
                      params={{
                        ...schemaDefaults({ properties: fields }),
                        ...selected.data.params,
                      }}
                      classNames={classNames}
                      onChange={(params) => patchSelected({ params })}
                    />
                  )}
                  {Object.entries(fields)
                    .filter(
                      ([key]) =>
                        !classificationRules ||
                        !['routes', 'thresholds', 'default_threshold'].includes(
                          key,
                        ),
                    )
                    .map(([key, schema]) => {
                      const value = selected.data.params[key] ?? schema.default;
                      const change = (next: unknown) =>
                        patchSelected({
                          params: { ...selected.data.params, [key]: next },
                        });
                      return (
                        <div className="cf-param" key={`${selected.id}-${key}`}>
                          <label>
                            {schema.title ?? key}
                            {schema.description && (
                              <small>{schema.description}</small>
                            )}
                          </label>
                          {selected.data.kind === 'detection_roi' &&
                          key === 'roi' ? (
                            <DetectionRoiEditor
                              value={
                                isDetectionRoi(value)
                                  ? value
                                  : { x: 0, y: 0, w: 1, h: 1 }
                              }
                              onChange={change}
                              image={referenceImage}
                              disabled={locked}
                            />
                          ) : schema.type === 'line' ||
                            schema.format === 'line' ? (
                            <LineParameterEditor
                              value={
                                isLine(value)
                                  ? value
                                  : { x1: 0.2, y1: 0.5, x2: 0.8, y2: 0.5 }
                              }
                              onChange={change}
                              image={referenceImage}
                              roi={upstreamDetectionRoi(
                                nodes,
                                edges,
                                selected.id,
                              )}
                              directional={Boolean(fields.direction)}
                              disabled={locked}
                            />
                          ) : schema.enum ? (
                            <select
                              aria-label={schema.title ?? key}
                              value={
                                ['string', 'number', 'boolean'].includes(
                                  typeof value,
                                )
                                  ? String(value as string | number | boolean)
                                  : ''
                              }
                              onChange={(event) =>
                                change(
                                  schema.enum?.find(
                                    (item) =>
                                      String(item) === event.target.value,
                                  ),
                                )
                              }
                            >
                              <option value="">請選擇</option>
                              {schema.enum.map((item) => (
                                <option key={String(item)} value={String(item)}>
                                  {String(item)}
                                </option>
                              ))}
                            </select>
                          ) : schema.type === 'boolean' ? (
                            <input
                              aria-label={schema.title ?? key}
                              type="checkbox"
                              checked={Boolean(value)}
                              onChange={(event) => change(event.target.checked)}
                            />
                          ) : ['number', 'integer'].includes(
                              schema.type ?? '',
                            ) ? (
                            <input
                              aria-label={schema.title ?? key}
                              type="number"
                              min={schema.minimum}
                              max={schema.maximum}
                              step={schema.type === 'integer' ? 1 : 'any'}
                              value={typeof value === 'number' ? value : ''}
                              onChange={(event) =>
                                change(
                                  event.target.value === ''
                                    ? null
                                    : Number(event.target.value),
                                )
                              }
                            />
                          ) : schema.type === 'object' ||
                            schema.type === 'array' ? (
                            <StructuredParameterField
                              key={`${selected.id}-${key}-${selected.data.definition_version}`}
                              value={value}
                              schema={schema}
                              label={schema.title ?? key}
                              onChange={change}
                            />
                          ) : (
                            <input
                              aria-label={schema.title ?? key}
                              value={typeof value === 'string' ? value : ''}
                              onChange={(event) => change(event.target.value)}
                            />
                          )}
                        </div>
                      );
                    })}
                  <button
                    type="button"
                    className="cf-danger"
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
              >
                <Play size={14} /> 試跑已保存版本
              </StudioButton>
              {dirty && (
                <small className="cf-hint">先保存目前修改，再試跑。</small>
              )}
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
      <ApplicationChat
        key={project.id}
        draft={{ project_id: project.id, name, nodes, edges }}
        disabled={locked}
        onApply={(plan, expected) => {
          if (
            locked ||
            plan.project_id !== project.id ||
            expected !==
              applicationContext({ project_id: project.id, name, nodes, edges })
          )
            return false;
          pendingFit.current = true;
          setAgentUndo({
            draft: { project_id: project.id, name, nodes, edges },
            applied: applicationContext(plan),
          });
          setNodes(plan.nodes.map((node) => ({ ...node, type: 'pipeline' })));
          setEdges(plan.edges);
          setName(plan.name);
          setLoadedId('');
          setSelectedId(null);
          setDirty(true);
          setPreview(null);
          setShowValidation(!plan.ready);
          setError('');
          setNotice('Agent 已更新畫布草稿，請檢查後保存流程版本。');
          return true;
        }}
      />
      {showEditor && (
        <CustomNodeEditor
          key={editorKey}
          projectId={project.id}
          initialDefinition={editingDefinition}
          currentFlow={{ name, nodes, edges }}
          upstreamSample={preview as unknown as JsonObject | undefined}
          onClose={() => setShowEditor(false)}
          onSaved={(saved, saveMode) => {
            setDefinitions((current) => [
              saved,
              ...current.filter(
                (item) =>
                  item.id !== saved.id || item.version !== saved.version,
              ),
            ]);
            if (editingNodeId && saveMode === 'replace') {
              setNodes((current) =>
                current.map((node) =>
                  node.id === editingNodeId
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
              );
              setDirty(true);
            } else addNode('custom_logic', saved);
            setNotice(
              `已加入「${saved.name}」v${saved.version}，請在畫布連接節點。`,
            );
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
