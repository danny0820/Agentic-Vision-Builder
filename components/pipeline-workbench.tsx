'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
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
import { Bot, Code2, Pencil, Plus, Save, Trash2, Play } from 'lucide-react';
import {
  api,
  type Project,
  type TrainingArtifact,
  type InspectionVersion,
} from '@/lib/inspection';
import {
  errorText,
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
import { HelpTip } from '@/components/node-help';
import ApplicationChat, {
  applicationContext,
} from '@/components/application-chat';
import ResizableWorkspace, {
  PanelResizeHandle,
} from '@/components/resizable-workspace';
import CustomNodeEditor from '@/components/custom-node-editor';
import ApplicationParameterFields from '@/components/application-parameter-fields';
import ApplicationNodeOperationDialog from '@/components/application-node-operation-dialog';
import type {
  AgentApplicationPlan,
  ApplicationDraft,
  AgentViewContext,
} from '@/lib/agent';

type PipelineWorkbenchProps = {
  project: Project;
  disabled?: boolean;
  active?: boolean;
  openCustomEditorSignal?: number;
  openCustomEditorPrompt?: string;
  applicationPlan?: AgentApplicationPlan | null;
  editPipelineRequest?: { projectId: string; id: string; nonce: number } | null;
  pipelineRevision?: number;
  onPipelinesChanged?: () => void;
  onDraftChange?: (draft: ApplicationDraft) => void;
  onContextChange?: (context: Partial<AgentViewContext>) => void;
};

function PipelineNodeView({ data, selected }: NodeProps<PipelineNode>) {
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
      >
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
    class_agnostic_nms: {
      type: 'boolean',
      title: '跨類別合併高度重疊框（計數用）',
      default: false,
    },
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
    class_agnostic: {
      type: 'boolean',
      title: '類別變動時保留同一物件編號',
      default: false,
    },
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
      minimum: 0,
      maximum: 300,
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
      minimum: 16,
      maximum: 2048,
    },
  },
};

function PipelineCanvas({
  project,
  disabled = false,
  active = true,
  openCustomEditorSignal = 0,
  openCustomEditorPrompt = '',
  applicationPlan,
  editPipelineRequest,
  pipelineRevision = 0,
  onPipelinesChanged,
  onDraftChange,
  onContextChange,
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
  useEffect(() => {
    onContextChange?.({
      project_id: project.id,
      selected_node_id: selectedId,
      pipeline_id: loadedId || null,
      version_id:
        nodes.find((node) => node.id === selectedId)?.data.version_id ?? null,
      has_unsaved_changes: dirty,
    });
  }, [project.id, selectedId, loadedId, dirty, nodes, onContextChange]);
  const [showEditor, setShowEditor] = useState(false);
  const [editingDefinition, setEditingDefinition] = useState<
    CustomDefinition | undefined
  >();
  const [editingNodeId, setEditingNodeId] = useState<string | null>(null);
  const [editorAgentPrompt, setEditorAgentPrompt] = useState('');
  const [createdAgentNodes, setCreatedAgentNodes] = useState<
    {
      id: string;
      name: string;
      version: number;
      request: string;
    }[]
  >([]);
  const [agentHandoffComplete, setAgentHandoffComplete] = useState(false);
  const [editorKey, setEditorKey] = useState(0);
  const [lastEditorSignal, setLastEditorSignal] = useState(0);
  const [imageId, setImageId] = useState(project.images[0]?.id ?? '');
  const [preview, setPreview] = useState<FramePayload | null>(null);
  const [busy, setBusy] = useState<
    'save' | 'preview' | 'load' | 'delete' | null
  >(null);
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
  const handledEditRequest = useRef<number | null>(null);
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
    setSelectedPipelineId('');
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

  if (openCustomEditorSignal !== lastEditorSignal) {
    setLastEditorSignal(openCustomEditorSignal);
    setEditingDefinition(undefined);
    setEditingNodeId(null);
    setEditorAgentPrompt(openCustomEditorPrompt);
    if (openCustomEditorPrompt) {
      setCreatedAgentNodes([]);
      setAgentHandoffComplete(false);
    }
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
    if (typeof node.data.params.line_id === 'string')
      node.data.params.line_id = `line-${node.id}`;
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

  function openEditor(
    custom?: CustomDefinition,
    nodeId?: string,
    agentPrompt = '',
  ) {
    setEditingDefinition(custom);
    setEditingNodeId(nodeId ?? null);
    setEditorAgentPrompt(agentPrompt);
    if (agentPrompt) {
      setCreatedAgentNodes([]);
      setAgentHandoffComplete(false);
    }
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

  const load = useCallback(
    async (id: string) => {
      if (!id) return;
      if (
        dirty &&
        !window.confirm(
          '目前應用畫布有未保存的修改。要載入所選流程並取代草稿嗎？',
        )
      )
        return;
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
        setSelectedPipelineId(saved.id);
        setDirty(false);
        setSelectedId(null);
        setPreview(null);
        setNotice(
          `已載入「${saved.name}」v${saved.version}。修改後可另存新版本。`,
        );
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
    },
    [definitions, dirty, project.id],
  );

  useEffect(() => {
    if (
      !active ||
      !editPipelineRequest ||
      editPipelineRequest.projectId !== project.id ||
      handledEditRequest.current === editPipelineRequest.nonce
    )
      return;
    handledEditRequest.current = editPipelineRequest.nonce;
    void load(editPipelineRequest.id);
  }, [active, editPipelineRequest, load, project.id]);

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
        `已保存「${saved.name}」v${saved.version}，可到 Real-time 載入。`,
      );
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

  function newBlankPipeline() {
    if (
      dirty &&
      !window.confirm(
        '目前應用畫布有未保存的修改。要建立空白流程並取代草稿嗎？',
      )
    )
      return false;
    setNodes([]);
    setEdges([]);
    setLoadedId('');
    setSelectedPipelineId('');
    setSelectedId(null);
    setDirty(false);
    setName('我的檢測流程');
    setPreview(null);
    setShowValidation(false);
    setError('');
    setNotice('已建立空白流程。');
    return true;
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
              value={selectedPipelineId}
              disabled={locked}
              onChange={(event) => {
                if (event.target.value === '__new__') {
                  if (!newBlankPipeline())
                    event.currentTarget.value = selectedPipelineId;
                } else setSelectedPipelineId(event.target.value);
              }}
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
          >
            <Pencil size={15} /> 修改流程
          </StudioButton>
          <StudioButton
            type="button"
            className="danger-quiet"
            onClick={() => void deleteSelectedPipeline()}
            busy={busy === 'delete'}
            disabled={locked || !selectedPipelineId}
          >
            <Trash2 size={15} /> 刪除流程
          </StudioButton>
          {(dirty ||
            (selectedPipelineId && selectedPipelineId !== loadedId)) && (
            <span className="cf-hint">{dirty ? '尚未保存' : '尚未載入'}</span>
          )}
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
                >
                  <Plus size={14} />
                  <span>{pipelineLabels[kind]}</span>
                </button>
              </HelpTip>
            ))}
            <h3>自訂節點</h3>
            <button
              type="button"
              className="cf-create-node"
              disabled={locked}
              onClick={() => openEditor()}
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
                  >
                    <Plus size={14} />
                    <span>{item.name}</span>
                    <small>v{item.version}</small>
                  </button>
                </HelpTip>
              ))}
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
            </div>
          )}
        </div>
        <aside className="cf-inspector" aria-label="節點設定">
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
                            .map((v) => (
                              <option
                                key={v.id}
                                value={`version:${v.id}`}
                                disabled={!v.valid}
                              >
                                {v.name}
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
                    >
                      <Bot size={14} /> 讓 Agent 修改功能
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
                      onApply={(params, selectedImageId) => {
                        patchSelected({ params });
                        setImageId(selectedImageId);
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
                    />
                  )}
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
        onCreateNode={(request) => openEditor(undefined, undefined, request)}
        createdNodes={agentHandoffComplete ? createdAgentNodes : []}
        externalNodeRequest={openCustomEditorPrompt}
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
          initialAgentPrompt={editorAgentPrompt}
          currentFlow={{ name, nodes, edges }}
          upstreamSample={preview as unknown as JsonObject | undefined}
          onClose={() => setShowEditor(false)}
          onCandidateBatchReplaced={() => {
            if (!editorAgentPrompt) return;
            setCreatedAgentNodes([]);
            setAgentHandoffComplete(false);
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
            if (editorAgentPrompt && saved.id && saved.version) {
              setCreatedAgentNodes((current) => [
                ...current,
                {
                  id: saved.id!,
                  name: saved.name,
                  version: saved.version!,
                  request: editorAgentPrompt,
                },
              ]);
              if (handoffComplete) {
                setAgentHandoffComplete(true);
                setEditorAgentPrompt('');
                setShowEditor(false);
              }
            }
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
