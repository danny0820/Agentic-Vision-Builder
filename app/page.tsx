'use client';
/* eslint-disable next/no-img-element -- Local dataset and inference images retain original pixels. */
import '../instrumentation-client';
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ReactFlow,
  ReactFlowProvider,
  Background,
  Controls,
  MiniMap,
  NodeToolbar,
  Position,
  applyNodeChanges,
  applyEdgeChanges,
  addEdge,
  useReactFlow,
  type NodeChange,
  type EdgeChange,
  type Connection,
  type Viewport,
} from '@xyflow/react';
import {
  Workflow,
  Images,
  Settings2,
  Play,
  Save,
  Plus,
  Undo2,
  Download,
  Upload,
  ScanLine,
  RefreshCw,
  Trash2,
  LockKeyhole,
  ArrowRight,
  XCircle,
  Sparkles,
} from 'lucide-react';
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs';
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import { Progress } from '@/components/ui/progress';
import StudioButton from '@/components/studio-button';
import WorkflowPresets from '@/components/workflow-presets';
import NodeIcon from '@/components/node-icon';
import { Choice } from '@/components/inspection-controls';
import NodeOperationDialog from '@/components/node-operation-dialog';
import AnnotationWorkspace from '@/components/annotation-workspace';
import NodeOutputPreview from '@/components/node-output-preview';
import InspectionNode, {
  NodeExecutionContext,
} from '@/components/inspection-node';
import TrainingPanel from '@/components/training-panel';
import InspectionReport from '@/components/inspection-report';
import CollapsibleSection from '@/components/collapsible-section';
import ResizableWorkspace, {
  PanelResizeHandle,
} from '@/components/resizable-workspace';
import { latestNodeOutputs } from '@/lib/node-preview-history';
import {
  api,
  labels,
  nodeContracts,
  decisionLabel,
  defaultTraining,
  methods,
  type Project,
  type Method,
  type WorkspaceMode,
  type Workspace,
  type Flow,
  type Kind,
  type InspectNode,
  type Asset,
  type Annotation,
  type Job,
  type TrainingArtifact,
  type InspectionVersion,
  type Plan,
} from '@/lib/inspection';
import '@xyflow/react/dist/style.css';
const nodeTypes = { inspection: InspectionNode };
type ModelStatus = {
  configured: boolean;
  loaded: boolean;
  message: string;
  model?: string;
  classes?: string[];
  demo?: boolean;
};
type Health = Partial<Record<Method, ModelStatus>>;
const active = (job: Job | null | undefined) =>
  !!job && ['queued', 'running'].includes(job.status);
const time = (stamp: number) => new Date(stamp * 1000).toLocaleString();
function workspaceOf(p: Project, workflow = p.workflow): Workspace {
  return {
    workflow,
    roi: p.roi,
    template_roi: p.template_roi,
    golden_id: p.golden_id,
    threshold: p.threshold,
    pixel_threshold: p.pixel_threshold ?? p.threshold,
    min_area: p.min_area,
    training: { ...defaultTraining, ...p.training },
  };
}
function normalize(p: Project): Project {
  return {
    ...p,
    method: p.method || 'patchcore',
    mode: p.mode || 'train',
    training: { ...defaultTraining, ...p.training },
    workspaces: p.workspaces || {},
    active_versions: p.active_versions || {},
    pixel_threshold: p.pixel_threshold ?? p.threshold,
    jobs: p.jobs || [],
    images: p.images || [],
  };
}
function signature(p: Project, f: Flow) {
  return JSON.stringify({
    method: p.method,
    mode: p.mode,
    version: p.active_versions?.[p.method],
    roi: p.roi,
    golden: p.golden_id,
    template: p.template_roi,
    threshold: p.threshold,
    pixel: p.pixel_threshold,
    area: p.min_area,
    nodes: f.nodes.map((n) => ({ id: n.id, data: n.data })),
    edges: f.edges.map((e) => [e.source, e.target, e.targetHandle]),
  });
}
function Studio() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [project, setProject] = useState<Project | null>(null);
  const [flow, setFlow] = useState<Flow>({ nodes: [], edges: [] });
  const [health, setHealth] = useState<Health | null>(null);
  const [tab, setTab] = useState('flow');
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState('');
  const [message, setMessage] = useState('');
  const [dirty, setDirty] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [shown, setShown] = useState<string | null>(null);
  const [selectedImage, setSelectedImage] = useState('');
  const [annotationDrafts, setAnnotationDrafts] = useState<
    Record<string, Annotation>
  >({});
  const [job, setJob] = useState<Job | null>(null);
  const [artifacts, setArtifacts] = useState<TrainingArtifact[]>([]);
  const [versions, setVersions] = useState<InspectionVersion[]>([]);
  const [history, setHistory] = useState<Record<string, Flow[]>>({});
  const [viewports, setViewports] = useState<Record<string, Viewport>>({});
  const [createOpen, setCreateOpen] = useState(false);
  const [newName, setNewName] = useState('');
  const [remove, setRemove] = useState<Asset | null>(null);
  const [uploadProgress, setUploadProgress] = useState('');
  const [resultImage, setResultImage] = useState('');
  const [resultFilter, setResultFilter] = useState('all');
  const [resultView, setResultView] = useState('overlay');
  const [planPrompt, setPlanPrompt] = useState(
    '檢查工件外觀，建立訓練流程並以獨立資料校準與測試。',
  );
  const [plan, setPlan] = useState<Plan | null>(null);
  const [resultsOpen, setResultsOpen] = useState(false);
  const uploadRef = useRef<HTMLInputElement>(null);
  const folderRef = useRef<HTMLInputElement>(null);
  const importRef = useRef<HTMLInputElement>(null);
  const actionLock = useRef(false);
  const { fitView } = useReactFlow();
  const running = active(job),
    locked = busy || running,
    isTrain = project?.mode === 'train',
    editable = isTrain && !locked;
  const workspaceKey = project
    ? `${project.id}:${project.method}:${project.mode}`
    : '';
  const node = flow.nodes.find((n) => n.id === selected),
    outputNode = flow.nodes.find((n) => n.id === shown);
  const version = versions.find(
    (v) => v.id === project?.active_versions[project.method],
  );
  const hasDrafts = !!project?.images.some((i) => !!annotationDrafts[i.id]);
  const projectRef = useRef(project);
  useEffect(() => {
    projectRef.current = project;
  }, [project]);
  const accept = useCallback((value: Project) => {
    const next = normalize(value);
    setProject(next);
    setFlow(next.workflow);
    setDirty(false);
  }, []);
  const rememberJob = useCallback((next: Job) => {
    setJob(next);
    setProject((p) =>
      p ? { ...p, jobs: [next, ...p.jobs.filter((j) => j.id !== next.id)] } : p,
    );
  }, []);
  async function action(fn: () => Promise<void>) {
    if (actionLock.current) return;
    actionLock.current = true;
    setBusy(true);
    setError('');
    setMessage('');
    try {
      await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      actionLock.current = false;
      setBusy(false);
    }
  }
  const refreshResources = useCallback(async (pid?: string) => {
    const id = pid || projectRef.current?.id;
    if (!id) return;
    const [a, v] = await Promise.all([
      api<TrainingArtifact[]>(`/projects/${id}/artifacts`),
      api<InspectionVersion[]>(`/projects/${id}/versions`),
    ]);
    if (projectRef.current?.id === id) {
      setArtifacts(a);
      setVersions(v);
    }
  }, []);
  async function refreshDataset(pid: string) {
    const remote = normalize(await api<Project>(`/projects/${pid}`));
    setProject((p) =>
      p?.id === pid
        ? {
            ...p,
            images: remote.images,
            revision: remote.revision,
            calibration: remote.calibration,
            jobs: remote.jobs,
            golden_id: remote.images.some((i) => i.id === p.golden_id)
              ? p.golden_id
              : null,
          }
        : p,
    );
    await refreshResources(pid);
    return remote;
  }
  async function persist(value: Project, workflow = flow) {
    const snapshot = workspaceOf(value, workflow);
    const saved = await api<Project>(`/projects/${value.id}`, 'PUT', {
      ...value,
      ...snapshot,
      workspaces: {
        ...value.workspaces,
        [`${value.method}:${value.mode}`]: snapshot,
      },
    });
    const next = normalize({ ...value, ...saved });
    accept(next);
    return next;
  }
  async function save() {
    if (!project) throw Error('請先建立專案');
    return persist(project);
  }
  async function openProject(pid: string) {
    if (project && dirty) await save();
    const next = normalize(await api<Project>(`/projects/${pid}`));
    accept(next);
    projectRef.current = next;
    setSelected(null);
    setShown(null);
    setSelectedImage(next.images[0]?.id || '');
    setJob(next.jobs.find((j) => active(j)) || next.jobs[0] || null);
    setArtifacts([]);
    setVersions([]);
    setPlan(null);
    await refreshResources(pid);
  }
  useEffect(() => {
    const controller = new AbortController();
    void (async () => {
      try {
        const [h, ps] = await Promise.all([
          api<Health>('/health', 'GET', undefined, controller.signal),
          api<Project[]>('/projects', 'GET', undefined, controller.signal),
        ]);
        if (controller.signal.aborted) return;
        setHealth(h);
        setProjects(ps);
        if (ps.length) {
          const next = normalize(
            await api<Project>(
              `/projects/${ps[0].id}`,
              'GET',
              undefined,
              controller.signal,
            ),
          );
          if (controller.signal.aborted) return;
          accept(next);
          projectRef.current = next;
          setSelectedImage(next.images[0]?.id || '');
          setJob(next.jobs.find((j) => active(j)) || next.jobs[0] || null);
          await refreshResources(next.id);
        }
      } catch (e) {
        if (!controller.signal.aborted)
          setError(e instanceof Error ? e.message : String(e));
      } finally {
        if (!controller.signal.aborted) setBusy(false);
      }
    })();
    return () => controller.abort();
  }, [accept, refreshResources]);
  useEffect(() => {
    if (!dirty && !hasDrafts) return;
    const listener = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener('beforeunload', listener);
    return () => window.removeEventListener('beforeunload', listener);
  }, [dirty, hasDrafts]);
  const jobId = job?.id;
  useEffect(() => {
    if (!jobId || !running) return;
    let disposed = false;
    const timer = setInterval(() => {
      void api<Job>(`/jobs/${jobId}`)
        .then(async (next) => {
          if (disposed) return;
          rememberJob(next);
          if (next.error) setError(next.error);
          if (!active(next)) await refreshResources();
        })
        .catch((e) => {
          if (!disposed) setError(String(e));
        });
    }, 800);
    return () => {
      disposed = true;
      clearInterval(timer);
    };
  }, [jobId, running, rememberJob, refreshResources]);
  async function switchWorkspace(method: Method, mode: WorkspaceMode) {
    if (!project || (project.method === method && project.mode === mode))
      return;
    const saved = await save();
    let nextWorkspace = saved.workspaces[`${method}:${mode}`];
    if (!nextWorkspace)
      nextWorkspace = {
        ...workspaceOf(saved),
        workflow: await api<Flow>(`/templates/${method}?mode=${mode}`),
        golden_id: null,
        template_roi: null,
        threshold: 1,
        pixel_threshold: 1,
        training: {
          ...defaultTraining,
          size:
            method === 'classifier' ? 224 : method === 'detector' ? 640 : 256,
        },
      };
    await persist(
      { ...saved, ...nextWorkspace, method, mode },
      nextWorkspace.workflow,
    );
    setSelected(null);
    setShown(null);
    setPlan(null);
    setJob(
      saved.jobs.find(
        (j) =>
          j.method === method &&
          (mode === 'train'
            ? j.kind === 'training' || j.kind === 'calibration'
            : j.kind === 'inference'),
      ) || null,
    );
    if (!viewports[`${project.id}:${method}:${mode}`])
      setTimeout(() => void fitView({ padding: 0.2, maxZoom: 1 }), 50);
  }
  function changeFlow(next: Flow) {
    if (!editable) return;
    setHistory((h) => ({
      ...h,
      [workspaceKey]: [
        ...(h[workspaceKey] || []).slice(-19),
        structuredClone(flow),
      ],
    }));
    setFlow(next);
    setDirty(true);
  }
  function nodesChanged(changes: NodeChange<InspectNode>[]) {
    const selection = changes.find((c) => c.type === 'select' && c.selected);
    if (selection?.type === 'select') setSelected(selection.id);
    const allowed = changes.filter(
      (c) => editable || c.type === 'dimensions' || c.type === 'select',
    );
    setFlow((f) => ({ ...f, nodes: applyNodeChanges(allowed, f.nodes) }));
    if (allowed.some((c) => c.type !== 'select' && c.type !== 'dimensions'))
      setDirty(true);
  }
  function edgesChanged(changes: EdgeChange[]) {
    const allowed = changes.filter((c) => editable || c.type === 'select');
    setFlow((f) => ({ ...f, edges: applyEdgeChanges(allowed, f.edges) }));
    if (allowed.some((c) => c.type !== 'select')) setDirty(true);
  }
  async function setAlignment(enabled: boolean) {
    if (!project || !editable) return;
    const source = flow.nodes.find((n) => n.data.kind === 'train_input');
    if (!source) throw Error('請先建立訓練資料節點');
    if (enabled) {
      const first = flow.edges.find((e) => e.source === source.id);
      if (!first) throw Error('請先連接訓練資料至下游節點');
      const id = crypto.randomUUID();
      changeFlow({
        nodes: [
          ...flow.nodes,
          {
            id,
            type: 'inspection',
            position: {
              x: source.position.x + 200,
              y: source.position.y - 170,
            },
            data: { kind: 'align', label: labels.align, match_threshold: 0.7 },
          },
        ],
        edges: [
          ...flow.edges.filter((e) => e.id !== first.id),
          { id: `a-${id}`, source: source.id, target: id },
          { ...first, source: id },
        ],
      });
      setSelected(id);
    } else {
      const alignment = flow.nodes.find((n) => n.data.kind === 'align');
      if (!alignment) return;
      const before = flow.edges.find((e) => e.target === alignment.id),
        after = flow.edges.find((e) => e.source === alignment.id);
      changeFlow({
        nodes: flow.nodes.filter((n) => n.id !== alignment.id),
        edges: [
          ...flow.edges.filter(
            (e) => e.source !== alignment.id && e.target !== alignment.id,
          ),
          ...(before && after ? [{ ...before, target: after.target }] : []),
        ],
      });
    }
  }
  async function runUntil(id: string) {
    if (!project) return;
    const target = flow.nodes.find((n) => n.id === id);
    setSelected(id);
    if (!target) return;
    if (isTrain && ['validation', 'publish'].includes(target.data.kind)) {
      document
        .querySelector('.training-panel')
        ?.scrollIntoView({ block: 'nearest' });
      setMessage('請在右側「品質規則與校準」或「保存檢測版本」完成此階段。');
      return;
    }
    await action(async () => {
      const saved = await save();
      if (
        isTrain &&
        [
          'feature_extract',
          'coreset',
          'memory_bank',
          'train_classifier',
          'train_detector',
        ].includes(target.data.kind)
      ) {
        if (hasDrafts) throw Error('請先保存標註草稿');
        rememberJob(
          await api<Job>(`/projects/${saved.id}/train`, 'POST', {
            method: saved.method,
            config: saved.training,
          }),
        );
        setMessage('已啟動完整訓練工作；訓練節點共用同一份資料快照。');
      } else {
        rememberJob(
          await api<Job>(`/projects/${saved.id}/run`, 'POST', {
            target_id: id,
            all_images: true,
            version_id: saved.active_versions[saved.method],
          }),
        );
        setShown(id);
      }
    });
  }
  async function runInference(split?: 'test') {
    if (!project) return;
    await action(async () => {
      if (hasDrafts) throw Error('請先保存標註草稿，再評估測試集');
      const saved = await save();
      if (!version?.valid) throw Error('請先選用有效的檢測版本');
      rememberJob(
        await api<Job>(`/projects/${saved.id}/run`, 'POST', {
          version_id: version.id,
          ...(split
            ? { split }
            : { image_ids: selectedImage ? [selectedImage] : [] }),
        }),
      );
      setResultsOpen(true);
    });
  }
  async function upload(files: File[]) {
    if (!project || !files.length) return;
    await action(async () => {
      const supported = files.filter((f) =>
        /\.(png|jpe?g|webp)$/i.test(f.name),
      );
      if (!supported.length) throw Error('請選擇 PNG、JPEG 或 WebP 圖片');
      const failures: string[] = [],
        ids: string[] = [];
      try {
        for (const [index, file] of supported.entries()) {
          setUploadProgress(
            `匯入 ${index + 1} / ${supported.length}：${file.name}`,
          );
          const form = new FormData();
          form.append('file', file);
          try {
            ids.push(
              (
                await api<{ id: string }>(
                  `/projects/${project.id}/images?split=${isTrain ? 'train' : 'test'}`,
                  'POST',
                  form,
                )
              ).id,
            );
          } catch (e) {
            failures.push(`${file.name}：${String(e)}`);
          }
        }
        await refreshDataset(project.id);
        if (ids.length) setSelectedImage(ids[0]);
        setMessage(
          `已匯入 ${ids.length} 張圖片，請在資料與標註設定類別、品質答案與資料切分。`,
        );
        if (failures.length) setError(failures.join('；'));
      } finally {
        setUploadProgress('');
      }
    });
  }
  const methodArtifacts = artifacts.filter((a) => a.method === project?.method),
    methodVersions = versions.filter((v) => v.method === project?.method),
    methodJobs = project?.jobs.filter((j) => j.method === project.method) || [];
  const outputEntries =
    project && outputNode
      ? ['input', 'train_input'].includes(outputNode.data.kind)
        ? project.images
            .filter((i) =>
              outputNode.data.kind === 'input'
                ? i.id !== project.golden_id
                : i.annotation.split === 'train',
            )
            .map((i) => ({
              output: {
                image_id: i.id,
                url: i.url,
                kind: outputNode.data.kind,
              },
              name: i.name,
              stale: false,
            }))
        : latestNodeOutputs(
            project.jobs.filter(
              (j) =>
                j.method === project.method &&
                (!j.snapshot?.mode || j.snapshot.mode === project.mode),
            ),
            outputNode.id,
            outputNode.data.kind,
            new Set(project.images.map((i) => i.id)),
            project.golden_id,
          ).map(({ output, job: j }) => ({
            output,
            name:
              project.images.find((i) => i.id === output.image_id)?.name ||
              output.image_id,
            stale:
              !j.snapshot ||
              signature(project, flow) !==
                signature(j.snapshot, j.snapshot.workflow),
          }))
      : [];
  const results = job?.results || [],
    visibleResults = results.filter(
      (r) =>
        resultFilter === 'all' ||
        r.decision === resultFilter ||
        (resultFilter === 'error' && r.error),
    );
  const result =
    visibleResults.find((r) => r.image_id === resultImage) || visibleResults[0];
  const palette: Kind[] = isTrain
    ? [
        'train_input',
        'align',
        'crop',
        'preprocess',
        ...(project?.method === 'patchcore'
          ? (['feature_extract', 'coreset', 'memory_bank'] as Kind[])
          : ([
              project?.method === 'classifier'
                ? 'train_classifier'
                : 'train_detector',
            ] as Kind[])),
        'validation',
        'publish',
      ]
    : flow.nodes.map((n) => n.data.kind);
  return (
    <main className="studio">
      <header className="topbar">
        <div className="brand">
          <ScanLine />
          InspectFlow AI<span>LOCAL</span>
        </div>
        <div className="top-status">
          <i className={health ? 'online' : ''} />
          {health ? '本機服務已連線' : '尚未連線'}
        </div>
      </header>
      <div className="workspace-title">
        <div className="project-selector">
          <label htmlFor="current-project">專案</label>
          <Choice
            id="current-project"
            label="切換專案"
            value={project?.id || ''}
            disabled={locked}
            onChange={(id) => void action(() => openProject(id))}
            options={[
              { value: '', label: '選擇或建立專案' },
              ...projects.map((p) => ({ value: p.id, label: p.name })),
            ]}
          />
          <StudioButton
            className="secondary"
            disabled={locked}
            onClick={() => setCreateOpen(true)}
          >
            <Plus size={16} />
            新增
          </StudioButton>
        </div>
        <div className="toolbar">
          <span className="muted">{dirty ? '草稿尚未儲存' : '草稿已儲存'}</span>
          <StudioButton
            className="primary save-action"
            disabled={locked || !project}
            onClick={() =>
              void action(async () => {
                await save();
                setMessage('流程草稿已儲存');
              })
            }
          >
            <Save size={16} />
            儲存草稿
          </StudioButton>
        </div>
      </div>
      <div className="lifecycle-feedback" aria-live="polite">
        {error && (
          <p className="notice error" role="alert">
            {error}
          </p>
        )}
        {message && <output className="notice">{message}</output>}
        {uploadProgress && <output>{uploadProgress}</output>}
      </div>
      <input
        hidden
        type="file"
        ref={uploadRef}
        multiple
        accept="image/png,image/jpeg,image/webp"
        onChange={(e) => {
          void upload(Array.from(e.target.files || []));
          e.target.value = '';
        }}
      />
      <input
        hidden
        type="file"
        ref={folderRef}
        multiple
        {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
        onChange={(e) => {
          void upload(Array.from(e.target.files || []));
          e.target.value = '';
        }}
      />
      <Dialog open={createOpen} onOpenChange={setCreateOpen}>
        <DialogContent>
          <DialogTitle>建立檢測專案</DialogTitle>
          <DialogDescription>
            每個專案保留三種方法各自的 Train／Inference 流程與版本。
          </DialogDescription>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void action(async () => {
                const p = normalize(
                  await api<Project>('/projects', 'POST', {
                    name: newName.trim(),
                  }),
                );
                setProjects(await api<Project[]>('/projects'));
                accept(p);
                projectRef.current = p;
                setJob(null);
                setSelectedImage('');
                setArtifacts([]);
                setVersions([]);
                setCreateOpen(false);
                setNewName('');
              });
            }}
          >
            <label>
              專案名稱
              <input
                value={newName}
                maxLength={100}
                onChange={(e) => setNewName(e.target.value)}
              />
            </label>
            <StudioButton
              type="submit"
              className="primary full"
              disabled={busy || !newName.trim()}
            >
              建立專案
            </StudioButton>
          </form>
        </DialogContent>
      </Dialog>
      {!project ? (
        <section className="empty-state panel lifecycle-empty">
          <Workflow size={40} />
          <h1>建立你的檢測流程</h1>
          <p>
            從 PatchCore、影像分類或物件偵測開始，訓練並保存版本後即可執行檢測。
          </p>
          <StudioButton
            className="primary"
            disabled={busy}
            onClick={() => setCreateOpen(true)}
          >
            建立第一個專案
          </StudioButton>
        </section>
      ) : (
        <>
          <Tabs
            value={tab}
            onValueChange={setTab}
            className="lifecycle-navigation"
          >
            <TabsList aria-label="主要工作區">
              <TabsTrigger value="flow">
                <Workflow size={16} />
                流程建置
              </TabsTrigger>
              <TabsTrigger value="data">
                <Images size={16} />
                資料與標註{hasDrafts ? ' · 未儲存' : ''}
              </TabsTrigger>
              <TabsTrigger value="settings">
                <Settings2 size={16} />
                模型與設定
              </TabsTrigger>
            </TabsList>
          </Tabs>
          {tab === 'flow' && (
            <>
              <div className="lifecycle-methods">
                <WorkflowPresets
                  selected={project.method}
                  disabled={locked}
                  onSelect={(method) =>
                    void action(() => switchWorkspace(method, project.mode))
                  }
                />
              </div>
              <section className="mode-bar" aria-label="流程模式">
                <div>
                  <Tabs
                    value={project.mode}
                    onValueChange={(mode) =>
                      void action(() =>
                        switchWorkspace(project.method, mode as WorkspaceMode),
                      )
                    }
                  >
                    <TabsList aria-label="切換 Train 或 Inference">
                      <TabsTrigger value="train" disabled={locked}>
                        Train 訓練
                      </TabsTrigger>
                      <TabsTrigger value="inference" disabled={locked}>
                        Inference 檢測
                      </TabsTrigger>
                    </TabsList>
                  </Tabs>
                  <p className="muted">
                    {isTrain
                      ? '建立訓練流程 → 校準品質規則 → 保存可重現的檢測版本'
                      : '選用已完成的檢測版本，依固定設定執行新圖片或獨立測試集'}
                  </p>
                </div>
                <div className="toolbar">
                  <StudioButton
                    className="secondary"
                    disabled={locked}
                    onClick={() => uploadRef.current?.click()}
                  >
                    <Upload size={16} />
                    上傳圖片
                  </StudioButton>
                  <StudioButton
                    className="secondary"
                    disabled={locked}
                    onClick={() => folderRef.current?.click()}
                  >
                    上傳資料夾
                  </StudioButton>
                </div>
              </section>
              {project.migration_required && (
                <p className="notice lifecycle-feedback">
                  舊異常流程已轉為 PatchCore
                  訓練草稿。請重新建庫與校準，歷史結果仍保留。
                </p>
              )}
              {job && (
                <section
                  className="job-progress panel"
                  aria-label="工作進度"
                  aria-busy={running}
                >
                  <div className="section-row">
                    <div>
                      <strong>
                        {job.kind === 'training'
                          ? '訓練工作'
                          : job.kind === 'calibration'
                            ? '校準工作'
                            : '檢測工作'}{' '}
                        · {job.stage || job.status}
                      </strong>
                      <p className="muted">
                        {job.progress} / {job.total} · {job.id.slice(0, 8)}
                        {job.version_id &&
                          ` · 版本 ${job.version_id.slice(0, 8)}`}
                      </p>
                    </div>
                    <div className="toolbar">
                      {running && (
                        <StudioButton
                          className="danger-quiet"
                          disabled={busy || job.cancel_requested}
                          onClick={() =>
                            void action(async () =>
                              rememberJob(
                                await api<Job>(
                                  `/jobs/${job.id}/cancel`,
                                  'POST',
                                ),
                              ),
                            )
                          }
                        >
                          <XCircle size={15} />
                          {job.cancel_requested ? '正在取消' : '取消工作'}
                        </StudioButton>
                      )}
                      <StudioButton
                        className="secondary"
                        onClick={() => setResultsOpen(true)}
                      >
                        工作與結果
                      </StudioButton>
                    </div>
                  </div>
                  <Progress
                    value={job.total ? (job.progress / job.total) * 100 : 0}
                    aria-label="工作完成比例"
                  />
                  {job.error && (
                    <p role="alert" className="notice error">
                      {job.error}
                    </p>
                  )}
                </section>
              )}
              <ResizableWorkspace className="lifecycle-workspace">
                <aside className="panel lifecycle-palette">
                  <PanelResizeHandle side="left" label="節點清單" />
                  <h2>{isTrain ? '訓練節點' : '版本流程節點'}</h2>
                  <p className="muted">
                    {isTrain
                      ? '點選節點設定；可拖曳節點與重新接線。'
                      : '核心設定已固定於檢測版本。'}
                  </p>
                  <div className="palette-items">
                    {palette.map((kind) => {
                      const item = flow.nodes.find((n) => n.data.kind === kind);
                      return (
                        <StudioButton
                          key={kind}
                          className="palette-item"
                          aria-pressed={selected === item?.id}
                          disabled={!item && !editable}
                          onClick={() => {
                            if (item) setSelected(item.id);
                            else if (kind === 'align')
                              void action(() => setAlignment(true));
                            else
                              changeFlow({
                                ...flow,
                                nodes: [
                                  ...flow.nodes,
                                  {
                                    id: crypto.randomUUID(),
                                    type: 'inspection',
                                    position: { x: 100, y: 40 },
                                    data: { kind, label: labels[kind] },
                                  },
                                ],
                              });
                          }}
                        >
                          <NodeIcon kind={kind} />
                          <span>{labels[kind]}</span>
                          {!item && <Plus size={13} />}
                        </StudioButton>
                      );
                    })}
                  </div>
                  {isTrain && (
                    <>
                      <label className="operation-checkbox">
                        <input
                          type="checkbox"
                          checked={flow.nodes.some(
                            (n) => n.data.kind === 'align',
                          )}
                          disabled={!editable}
                          onChange={(e) => {
                            const enabled = e.target.checked;
                            void action(() => setAlignment(enabled));
                          }}
                        />
                        使用模板定位
                      </label>
                      <StudioButton
                        className="secondary full"
                        disabled={!editable}
                        onClick={() =>
                          void action(async () => {
                            changeFlow(
                              await api<Flow>(
                                `/templates/${project.method}?mode=train`,
                              ),
                            );
                            setMessage(
                              '已載入預設訓練流程，可復原回上一份草稿',
                            );
                          })
                        }
                      >
                        重設目前流程
                      </StudioButton>
                    </>
                  )}
                </aside>
                <section className="panel lifecycle-canvas">
                  <div className="canvas-toolbar">
                    <strong>
                      {methods.find((m) => m.value === project.method)?.label} ·{' '}
                      {isTrain ? 'Train' : 'Inference'}
                    </strong>
                    <div className="toolbar">
                      <StudioButton
                        className="secondary"
                        disabled={!editable || !history[workspaceKey]?.length}
                        aria-label="復原流程變更"
                        onClick={() => {
                          const stack = history[workspaceKey];
                          if (stack?.length) {
                            setFlow(stack[stack.length - 1]);
                            setHistory((h) => ({
                              ...h,
                              [workspaceKey]: stack.slice(0, -1),
                            }));
                            setDirty(true);
                          }
                        }}
                      >
                        <Undo2 size={15} />
                      </StudioButton>
                      <StudioButton
                        className="secondary"
                        onClick={() =>
                          void fitView({ padding: 0.2, maxZoom: 1 })
                        }
                      >
                        適合畫布
                      </StudioButton>
                      <StudioButton
                        className="secondary"
                        disabled={locked}
                        onClick={() =>
                          void action(async () => {
                            await api('/validate', 'POST', { workflow: flow });
                            setMessage('流程節點與接線通過驗證');
                          })
                        }
                      >
                        檢查接線
                      </StudioButton>
                    </div>
                  </div>
                  <div className="lifecycle-flow-surface">
                    <NodeExecutionContext.Provider
                      value={{
                        run: (id) => void runUntil(id),
                        show: (id) => {
                          setShown((old) => (old === id ? null : id));
                          setSelected(id);
                        },
                        shownNodeId: shown,
                        running: locked,
                        canRun: !!project.images.length,
                        canRunReference: !!project.golden_id,
                        mode: project.mode,
                      }}
                    >
                      <ReactFlow
                        key={`${project.id}:${project.method}:${project.mode}`}
                        nodes={flow.nodes}
                        edges={flow.edges}
                        nodeTypes={nodeTypes}
                        onNodesChange={nodesChanged}
                        onEdgesChange={edgesChanged}
                        onConnect={(connection: Connection) =>
                          changeFlow({
                            ...flow,
                            edges: addEdge(connection, flow.edges),
                          })
                        }
                        onNodeClick={(_, item) => setSelected(item.id)}
                        nodesDraggable={!!editable}
                        nodesConnectable={!!editable}
                        deleteKeyCode={
                          editable ? ['Backspace', 'Delete'] : null
                        }
                        fitView={!viewports[workspaceKey]}
                        defaultViewport={viewports[workspaceKey]}
                        onMoveEnd={(_, viewport) =>
                          setViewports((previous) => ({
                            ...previous,
                            [workspaceKey]: viewport,
                          }))
                        }
                        fitViewOptions={{ padding: 0.18, maxZoom: 0.8 }}
                        minZoom={0.15}
                        maxZoom={1.5}
                        defaultEdgeOptions={{ type: 'smoothstep' }}
                      >
                        <Background gap={24} />
                        <Controls showInteractive={false} />
                        <MiniMap pannable zoomable />
                        {outputNode && (
                          <NodeToolbar
                            nodeId={outputNode.id}
                            isVisible
                            position={Position.Bottom}
                            offset={16}
                          >
                            {isTrain &&
                            ![
                              'train_input',
                              'align',
                              'crop',
                              'preprocess',
                            ].includes(outputNode.data.kind) ? (
                              <section
                                className="node-output-preview nodrag nopan nowheel"
                                aria-label={`${labels[outputNode.data.kind]}產物資訊`}
                              >
                                <div className="node-output-header">
                                  <strong>
                                    {labels[outputNode.data.kind]}
                                  </strong>
                                  <button
                                    type="button"
                                    aria-label="收合產物資訊"
                                    onClick={() => setShown(null)}
                                  >
                                    <XCircle size={16} />
                                  </button>
                                </div>
                                <div className="node-resource-preview">
                                  <p>
                                    {running
                                      ? `工作進度：${job?.stage || job?.status} · ${job?.progress}/${job?.total}`
                                      : '最近完成的產物／已保存設定'}
                                  </p>
                                  <pre className="metadata-json">
                                    {JSON.stringify(
                                      outputNode.data.kind === 'validation'
                                        ? project.calibration?.report || {
                                            status: '尚未完成校準',
                                          }
                                        : outputNode.data.kind === 'publish'
                                          ? methodVersions.map((v) => ({
                                              id: v.id,
                                              name: v.name,
                                              valid: v.valid,
                                            }))
                                          : methodArtifacts[0]?.metadata || {
                                              status: '尚無已完成訓練產物',
                                            },
                                      null,
                                      2,
                                    )}
                                  </pre>
                                </div>
                              </section>
                            ) : (
                              <NodeOutputPreview
                                key={`${outputNode.id}:${project.mode}`}
                                kind={outputNode.data.kind}
                                entries={outputEntries}
                                running={running}
                                initialImageId={selectedImage}
                                onClose={() => setShown(null)}
                              />
                            )}
                          </NodeToolbar>
                        )}
                      </ReactFlow>
                    </NodeExecutionContext.Provider>
                  </div>
                  {!isTrain && (
                    <p className="version-lock-note">
                      <LockKeyhole size={15} />
                      {version
                        ? `「${version.name}」的模型、ROI、前處理與判定規則已固定`
                        : '請在右側選擇有效檢測版本'}
                    </p>
                  )}
                </section>
                <aside className="panel lifecycle-inspector">
                  <PanelResizeHandle side="right" label="節點與訓練設定" />
                  {!isTrain && (
                    <CollapsibleSection title="檢測版本">
                      <label htmlFor="inference-version">
                        已完成版本
                        <Choice
                          id="inference-version"
                          label="選用檢測版本"
                          value={version?.id || ''}
                          disabled={locked}
                          onChange={(id) =>
                            void action(async () => {
                              const next = await api<Project>(
                                `/projects/${project.id}/versions/${id}/activate`,
                                'POST',
                              );
                              accept({ ...project, ...next });
                              setSelected(null);
                              setShown(null);
                              setMessage('已載入檢測版本與完整流程設定');
                            })
                          }
                          options={[
                            {
                              value: '',
                              label: methodVersions.length
                                ? '請選擇版本'
                                : '尚無完成版本',
                            },
                            ...methodVersions.map((v) => ({
                              value: v.id,
                              label: `${v.name}${v.valid ? '' : '（無效）'}`,
                            })),
                          ]}
                        />
                      </label>
                      {version && (
                        <p className="muted">
                          {time(version.created)} ·{' '}
                          {version.recognition_only
                            ? '僅辨識 UNSCORED'
                            : '品質判定'}
                          {version.reason && ` · ${version.reason}`}
                        </p>
                      )}
                      {!version?.valid && (
                        <p className="notice">
                          {version?.reason ||
                            '先到 Train 完成訓練與校準，並保存檢測版本。'}
                        </p>
                      )}
                      <label htmlFor="inference-image">
                        待測圖片
                        <Choice
                          id="inference-image"
                          label="待測圖片"
                          value={selectedImage}
                          onChange={setSelectedImage}
                          disabled={locked}
                          options={[
                            { value: '', label: '請選擇圖片' },
                            ...project.images
                              .filter((i) => i.id !== project.golden_id)
                              .map((i) => ({ value: i.id, label: i.name })),
                          ]}
                        />
                      </label>
                      <StudioButton
                        className="primary full"
                        disabled={locked || !version?.valid || !selectedImage}
                        onClick={() => void runInference()}
                      >
                        <Play size={16} />
                        檢測目前圖片
                      </StudioButton>
                      <StudioButton
                        className="secondary full"
                        disabled={locked || !version?.valid || hasDrafts}
                        onClick={() => void runInference('test')}
                      >
                        評估獨立測試集
                      </StudioButton>
                      <StudioButton
                        className="secondary full"
                        disabled={locked}
                        onClick={() =>
                          void action(async () => {
                            const saved = await save(),
                              recipe = version?.recipe;
                            if (recipe) {
                              const template = await api<Flow>(
                                `/templates/${project.method}?mode=train${recipe.workflow.nodes.some((n) => n.data.kind === 'align') ? '&align=true' : ''}`,
                              );
                              const sourceWorkspace = {
                                ...workspaceOf(recipe),
                                workflow: template,
                                training: {
                                  ...defaultTraining,
                                  ...version.config,
                                },
                              };
                              await persist(
                                {
                                  ...saved,
                                  ...sourceWorkspace,
                                  mode: 'train',
                                  workspaces: {
                                    ...saved.workspaces,
                                    [`${saved.method}:train`]: sourceWorkspace,
                                  },
                                },
                                template,
                              );
                            } else
                              await switchWorkspace(project.method, 'train');
                            setSelected(null);
                            setShown(null);
                            setMessage(
                              '已建立 Train 草稿，既有檢測版本保留不變。',
                            );
                          })
                        }
                      >
                        <ArrowRight size={15} />
                        {version
                          ? '從此版本建立 Train 草稿'
                          : '前往 Train 訓練'}
                      </StudioButton>
                    </CollapsibleSection>
                  )}
                  <CollapsibleSection
                    title={node ? labels[node.data.kind] : '節點操作'}
                  >
                    {node ? (
                      <>
                        <p>{nodeContracts[node.data.kind].description}</p>
                        <dl className="node-contract">
                          <dt>輸入</dt>
                          <dd>{nodeContracts[node.data.kind].input}</dd>
                          <dt>輸出</dt>
                          <dd>{nodeContracts[node.data.kind].output}</dd>
                        </dl>
                        {[
                          'input',
                          'train_input',
                          'reference',
                          'crop',
                          'align',
                          'preprocess',
                          'detection_filter',
                          'detection_decision',
                          'classification_decision',
                          'classifier',
                          'detector',
                        ].includes(node.data.kind) && (
                          <NodeOperationDialog
                            key={`${workspaceKey}:${node.id}`}
                            project={{ ...project, workflow: flow }}
                            node={node}
                            selectedImage={selectedImage}
                            disabled={
                              locked || (!isTrain && node.data.kind !== 'input')
                            }
                            uploadProgress={uploadProgress}
                            modelMessage={health?.[project.method]?.message}
                            onUpload={() => uploadRef.current?.click()}
                            onFolder={() => folderRef.current?.click()}
                            onRemove={setRemove}
                            onModelSettings={() => setTab('settings')}
                            onApply={async (changes) => {
                              let training = project.training;
                              if (
                                node.data.kind === 'preprocess' &&
                                changes.data.size
                              )
                                training = {
                                  ...training,
                                  size: changes.data.size,
                                };
                              const nextFlow = {
                                ...flow,
                                nodes: flow.nodes.map((n) =>
                                  n.id === node.id
                                    ? { ...n, data: changes.data }
                                    : n,
                                ),
                              };
                              await persist(
                                { ...project, ...changes.project, training },
                                nextFlow,
                              );
                              setSelectedImage(changes.selectedImage);
                              setMessage('節點設定已保存');
                            }}
                          />
                        )}
                        <div className="toolbar">
                          <StudioButton
                            className="secondary"
                            disabled={locked}
                            onClick={() => void runUntil(node.id)}
                          >
                            <Play size={15} />
                            執行至此
                          </StudioButton>
                          <StudioButton
                            className="secondary"
                            onClick={() => setShown(node.id)}
                          >
                            顯示輸出
                          </StudioButton>
                          {isTrain && (
                            <StudioButton
                              className="danger-quiet"
                              disabled={!editable}
                              aria-label="移除此節點"
                              onClick={() => {
                                changeFlow({
                                  nodes: flow.nodes.filter(
                                    (n) => n.id !== node.id,
                                  ),
                                  edges: flow.edges.filter(
                                    (e) =>
                                      e.source !== node.id &&
                                      e.target !== node.id,
                                  ),
                                });
                                setSelected(null);
                              }}
                            >
                              <Trash2 size={15} />
                            </StudioButton>
                          )}
                        </div>
                        {!isTrain && (
                          <p className="muted">
                            ROI、模型與規則由檢測版本提供，需修改時請建立 Train
                            草稿。
                          </p>
                        )}
                      </>
                    ) : (
                      <p>點選畫布或左側清單的節點，查看輸入、輸出及設定。</p>
                    )}
                  </CollapsibleSection>
                  {isTrain && (
                    <TrainingPanel
                      key={`${project.id}:${project.method}`}
                      project={{ ...project, workflow: flow }}
                      artifacts={methodArtifacts}
                      job={job}
                      disabled={locked}
                      hasDrafts={hasDrafts}
                      prepare={save}
                      onConfig={(training) => {
                        setProject({ ...project, training });
                        setFlow({
                          ...flow,
                          nodes: flow.nodes.map((n) =>
                            n.data.kind === 'preprocess'
                              ? {
                                  ...n,
                                  data: { ...n.data, size: training.size },
                                }
                              : n,
                          ),
                        });
                        setDirty(true);
                      }}
                      onProject={(next) => accept({ ...project, ...next })}
                      onJob={rememberJob}
                      onBusyChange={(value) => {
                        setBusy(value);
                        actionLock.current = value;
                      }}
                      onRefresh={() => refreshResources()}
                      onData={() => setTab('data')}
                      onInference={() =>
                        void action(() =>
                          switchWorkspace(project.method, 'inference'),
                        )
                      }
                    />
                  )}
                </aside>
              </ResizableWorkspace>
            </>
          )}
          {tab === 'data' && (
            <AnnotationWorkspace
              key={project.id + project.method}
              project={project}
              selectedId={selectedImage}
              onSelect={setSelectedImage}
              drafts={annotationDrafts}
              onChange={(id, annotation) =>
                setAnnotationDrafts((drafts) => {
                  const next = { ...drafts };
                  if (
                    JSON.stringify(
                      project.images.find((i) => i.id === id)?.annotation,
                    ) === JSON.stringify(annotation)
                  )
                    delete next[id];
                  else next[id] = annotation;
                  return next;
                })
              }
              onSave={async (id, annotation) => {
                let saved = false;
                await action(async () => {
                  await api(
                    `/projects/${project.id}/images/${id}`,
                    'PUT',
                    annotation,
                  );
                  await refreshDataset(project.id);
                  setAnnotationDrafts((drafts) => {
                    const next = { ...drafts };
                    if (JSON.stringify(next[id]) === JSON.stringify(annotation))
                      delete next[id];
                    return next;
                  });
                  saved = true;
                  setMessage('標註已保存');
                });
                return saved;
              }}
              onRemove={setRemove}
              onUpload={() => uploadRef.current?.click()}
              onFolder={() => folderRef.current?.click()}
              busy={locked}
              uploadProgress={uploadProgress}
            />
          )}
          {tab === 'settings' && (
            <section className="lifecycle-settings">
              <div className="panel">
                <h2>本機模型環境</h2>
                {methods.map(({ value, label }) => (
                  <section className="model-status" key={value}>
                    <h3>{label}</h3>
                    <p>{health?.[value]?.message || '未連線'}</p>
                    <p className="muted">{health?.[value]?.model}</p>
                    {health?.[value]?.demo && (
                      <p className="notice">
                        此為通用模型，需以工件資料訓練及驗證。
                      </p>
                    )}
                    <StudioButton
                      className="secondary"
                      disabled={locked}
                      onClick={() =>
                        void action(async () => {
                          await api(`/models/${value}/verify`, 'POST');
                          setHealth(await api<Health>('/health'));
                          setMessage('已完成實際模型載入與推論驗證');
                        })
                      }
                    >
                      驗證並載入
                    </StudioButton>
                    {health?.[value]?.classes?.length ? (
                      <details>
                        <summary>模型類別</summary>
                        <p>{health[value]?.classes?.join('、')}</p>
                      </details>
                    ) : null}
                  </section>
                ))}
                <StudioButton
                  className="secondary"
                  onClick={() =>
                    void action(async () =>
                      setHealth(await api<Health>('/health')),
                    )
                  }
                >
                  <RefreshCw size={15} />
                  更新狀態
                </StudioButton>
              </div>
              <div className="panel">
                <h2>流程檔案</h2>
                <p>
                  目前 {project.method} · {project.mode}
                  。匯入前會驗證節點順序；Train 可修改草稿。
                </p>
                <StudioButton
                  className="secondary full"
                  onClick={() => {
                    const url = URL.createObjectURL(
                      new Blob([JSON.stringify(flow, null, 2)], {
                        type: 'application/json',
                      }),
                    );
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = `${project.method}-${project.mode}-workflow.json`;
                    a.click();
                    URL.revokeObjectURL(url);
                  }}
                >
                  <Download size={16} />
                  匯出目前流程
                </StudioButton>
                <input
                  type="file"
                  hidden
                  ref={importRef}
                  accept="application/json"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    e.target.value = '';
                    if (file)
                      void action(async () => {
                        if (file.size > 200000)
                          throw Error('流程檔上限 200 KB');
                        const imported = JSON.parse(await file.text()) as Flow;
                        await api('/validate', 'POST', { workflow: imported });
                        changeFlow(imported);
                        setMessage('流程已匯入目前 Train 草稿');
                      });
                  }}
                />
                <StudioButton
                  className="secondary full"
                  disabled={!editable}
                  onClick={() => importRef.current?.click()}
                >
                  匯入 Train 流程
                </StudioButton>
                <details className="assistant">
                  <summary>
                    <Sparkles size={15} /> 流程助手
                  </summary>
                  <label>
                    描述檢測需求
                    <textarea
                      value={planPrompt}
                      onChange={(e) => setPlanPrompt(e.target.value)}
                    />
                  </label>
                  <StudioButton
                    className="secondary"
                    disabled={!editable || !planPrompt.trim()}
                    onClick={() =>
                      void action(async () => {
                        await save();
                        setPlan(
                          await api<Plan>(
                            `/projects/${project.id}/plan`,
                            'POST',
                            {
                              prompt: planPrompt,
                              method: project.method,
                              mode: project.mode,
                            },
                          ),
                        );
                      })
                    }
                  >
                    產生流程建議
                  </StudioButton>
                  {plan && (
                    <>
                      <p>{plan.explanation}</p>
                      <ul>
                        {plan.todos.map((t) => (
                          <li key={t}>{t}</li>
                        ))}
                      </ul>
                      <StudioButton
                        className="secondary"
                        disabled={!editable}
                        onClick={() => {
                          changeFlow(plan.workflow);
                          setTab('flow');
                        }}
                      >
                        套用建議到 Train 草稿
                      </StudioButton>
                    </>
                  )}
                </details>
              </div>
            </section>
          )}
          <Dialog open={resultsOpen} onOpenChange={setResultsOpen}>
            <DialogContent className="lifecycle-results-dialog">
              <DialogTitle>工作紀錄與檢測結果</DialogTitle>
              <DialogDescription>
                每次工作保留執行快照、版本及個別圖片失敗原因；結果不會自動變成人工標註。
              </DialogDescription>
              <label htmlFor="history-job">
                歷史工作
                <Choice
                  id="history-job"
                  label="歷史工作"
                  value={job?.id || ''}
                  disabled={running}
                  onChange={(id) =>
                    void action(async () => {
                      rememberJob(await api<Job>(`/jobs/${id}`));
                      setResultImage('');
                    })
                  }
                  options={[
                    { value: '', label: '尚無工作' },
                    ...methodJobs.map((j) => ({
                      value: j.id,
                      label: `${time(j.created)} · ${j.kind || j.split} · ${j.status}`,
                    })),
                  ]}
                />
              </label>
              {job && (
                <>
                  <p>
                    {job.stage || job.status} · {job.progress}/{job.total} ·{' '}
                    {job.version_id
                      ? `版本 ${job.version_id}`
                      : `產物 ${job.artifact_id || '尚未產生'}`}
                  </p>
                  <InspectionReport
                    key={job.id}
                    job={job}
                    versions={versions}
                  />
                  {job.metrics && (
                    <details>
                      <summary>訓練／驗證指標</summary>
                      <pre className="metadata-json">
                        {JSON.stringify(job.metrics, null, 2)}
                      </pre>
                    </details>
                  )}
                  {job.error && (
                    <p role="alert" className="notice error">
                      {job.error}
                    </p>
                  )}
                  <div className="section-row">
                    <h2>逐張結果（{results.length}）</h2>
                    <Choice
                      label="結果篩選"
                      value={resultFilter}
                      onChange={setResultFilter}
                      options={[
                        { value: 'all', label: '全部結果' },
                        { value: 'OK', label: '正常 OK' },
                        { value: 'NG', label: '異常 NG' },
                        { value: 'UNKNOWN', label: '無法判定' },
                        { value: 'UNSCORED', label: '僅辨識' },
                        { value: 'error', label: '執行失敗' },
                      ]}
                    />
                  </div>
                  <div className="result-thumbs">
                    {visibleResults.map((r) => (
                      <StudioButton
                        key={r.image_id}
                        className={`result-thumb ${result?.image_id === r.image_id ? 'active' : ''}`}
                        onClick={() => setResultImage(r.image_id)}
                      >
                        <img
                          src={`/api/projects/${project.id}/images/${r.image_id}/file`}
                          alt={r.name}
                        />
                        <span className={`verdict ${r.decision}`}>
                          {decisionLabel(r.decision)}
                        </span>
                        <small>{r.name}</small>
                      </StudioButton>
                    ))}
                  </div>
                  {result && (
                    <>
                      <div className="section-row">
                        <h3>{result.name}</h3>
                        <Choice
                          label="結果影像"
                          value={resultView}
                          onChange={setResultView}
                          options={[
                            { value: 'overlay', label: '判定疊圖' },
                            ...(result.heat
                              ? [{ value: 'heat', label: '固定色階熱圖' }]
                              : []),
                            { value: 'crop', label: '檢查 ROI' },
                            { value: 'original', label: '原始圖片' },
                          ]}
                        />
                      </div>
                      {result.error ? (
                        <p role="alert" className="notice error">
                          {result.error}
                        </p>
                      ) : (
                        <>
                          <figure className="lifecycle-result-image">
                            <img
                              src={
                                resultView === 'original'
                                  ? `/api/projects/${project.id}/images/${result.image_id}/file`
                                  : result[
                                      resultView as 'overlay' | 'crop' | 'heat'
                                    ] || result.overlay
                              }
                              alt={`${result.name} ${resultView}`}
                            />
                            <figcaption>
                              {decisionLabel(result.decision)} · 品質答案{' '}
                              {result.actual} · {result.ms} ms
                            </figcaption>
                          </figure>
                          <p>
                            {result.image_score !== undefined ||
                            result.max_score !== undefined
                              ? `異常分數 ${(result.image_score ?? result.max_score)?.toFixed(4)} · `
                              : ''}
                            {result.predicted_class &&
                              `分類 ${result.predicted_class} · 信心 ${((result.confidence || 0) * 100).toFixed(1)}%`}
                            {result.detections &&
                              `物件 ${result.detections.length} 個`}
                          </p>
                          {result.decision === 'NG' &&
                            result.regions?.length === 0 &&
                            job.method === 'patchcore' && (
                              <p className="notice">
                                整圖判定 NG；目前區域門檻／面積條件下無定位框。
                              </p>
                            )}
                          {result.detections && (
                            <p>
                              {result.detections
                                .map(
                                  (d) =>
                                    `${d.name} ${(d.confidence * 100).toFixed(1)}%`,
                                )
                                .join('、')}
                            </p>
                          )}
                          <details>
                            <summary>各節點執行紀錄</summary>
                            <table>
                              <thead>
                                <tr>
                                  <th>節點</th>
                                  <th>輸出尺寸</th>
                                  <th>耗時</th>
                                </tr>
                              </thead>
                              <tbody>
                                {result.traces?.map((trace) => (
                                  <tr key={trace.id}>
                                    <td>{labels[trace.kind] || trace.kind}</td>
                                    <td>{trace.shape.join(' × ')}</td>
                                    <td>{trace.ms} ms</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </details>
                        </>
                      )}
                    </>
                  )}
                  {!results.length && (
                    <p className="muted">
                      {running
                        ? '工作執行中，結果會逐步出現。'
                        : job.kind === 'training'
                          ? '訓練產物與驗證資訊請在 Train 的「訓練產物與驗證」查看。'
                          : '此工作尚無圖片結果。'}
                    </p>
                  )}
                </>
              )}
            </DialogContent>
          </Dialog>
        </>
      )}
      <Dialog
        open={!!remove}
        onOpenChange={(open) => {
          if (!open) setRemove(null);
        }}
      >
        <DialogContent>
          <DialogTitle>移除這張資料集圖片？</DialogTitle>
          <DialogDescription>
            {remove?.name}{' '}
            將從目前專案資料集移除。依賴此圖的訓練產物或校準可能失效。
          </DialogDescription>
          <div className="toolbar">
            <StudioButton className="secondary" onClick={() => setRemove(null)}>
              取消
            </StudioButton>
            <StudioButton
              className="danger-quiet"
              disabled={locked}
              onClick={() =>
                void action(async () => {
                  if (!project || !remove) return;
                  await api(
                    `/projects/${project.id}/images/${remove.id}`,
                    'DELETE',
                  );
                  const next = await refreshDataset(project.id);
                  setSelectedImage(next.images[0]?.id || '');
                  setAnnotationDrafts((drafts) => {
                    const copy = { ...drafts };
                    delete copy[remove.id];
                    return copy;
                  });
                  setRemove(null);
                })
              }
            >
              移除圖片
            </StudioButton>
          </div>
        </DialogContent>
      </Dialog>
    </main>
  );
}
export default function Home() {
  return (
    <ReactFlowProvider>
      <Studio />
    </ReactFlowProvider>
  );
}
