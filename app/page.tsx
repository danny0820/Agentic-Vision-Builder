'use client';
import { useEffect, useRef, useState, useCallback } from 'react';
import {
  ReactFlow,
  ReactFlowProvider,
  Background,
  Controls,
  MiniMap,
  addEdge,
  applyNodeChanges,
  applyEdgeChanges,
  useReactFlow,
  type NodeChange,
  type EdgeChange,
  type Connection,
} from '@xyflow/react';
import {
  Workflow,
  Images,
  SlidersHorizontal,
  Settings2,
  Play,
  Save,
  Plus,
  Undo2,
  Upload,
  Download,
  ScanLine,
  Sparkles,
  CheckCircle2,
  AlertTriangle,
  ArrowRight,
  RefreshCw,
} from 'lucide-react';
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Slider } from '@/components/ui/slider';
import { Progress } from '@/components/ui/progress';
import {
  Table,
  TableHeader,
  TableRow,
  TableHead,
  TableBody,
  TableCell,
} from '@/components/ui/table';
import {
  AlertDialog,
  AlertDialogContent,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogCancel,
  AlertDialogAction,
} from '@/components/ui/alert-dialog';
import StudioButton from '@/components/studio-button';
import WorkflowPresets from '@/components/workflow-presets';
import NodeIcon from '@/components/node-icon';
import { Choice } from '@/components/inspection-controls';
import RegionEditor from '@/components/region-editor';
import AnnotationWorkspace from '@/components/annotation-workspace';
import NodeOutputPreview from '@/components/node-output-preview';
import ThresholdTuner from '@/components/threshold-tuner';
import InspectionNode, {
  NodeExecutionContext,
} from '@/components/inspection-node';
import {
  api,
  labels,
  nodeContracts,
  type Kind,
  type InspectNode,
  type Flow,
  type Project,
  type Asset,
  type Annotation,
  type Job,
  type Plan,
  type Report,
} from '@/lib/inspection';
import '@xyflow/react/dist/style.css';

// Node execution and preview controls share the editor state through context.
const nodeTypes = { inspection: InspectionNode };
const methodOptions = [
  { value: 'auto', label: '根據需求選擇' },
  { value: 'dinov3', label: 'DINOv3 異常比對' },
  { value: 'pixel_compare', label: '像素差異（非 AI）' },
  { value: 'detector', label: '物件偵測流程' },
  { value: 'classifier', label: '分類流程' },
];
type ModelStatus = {
  configured: boolean;
  loaded: boolean;
  message: string;
  classes?: string[];
  model?: string;
  demo?: boolean;
};
function Studio() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [project, setProject] = useState<Project | null>(null);
  const [flow, setFlow] = useState<Flow>({ nodes: [], edges: [] });
  const [tab, setTab] = useState('flow');
  const [health, setHealth] = useState<{
    dinov3: ModelStatus;
    classifier: ModelStatus;
    detector: ModelStatus;
    agent: { mode: string; message: string };
  } | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [dirty, setDirty] = useState(false);
  const [name, setName] = useState('');
  const [showCreate, setShowCreate] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [showNodeOutput, setShowNodeOutput] = useState(false);
  const [selectedImage, setSelectedImage] = useState('');
  const [annotationDrafts, setAnnotationDrafts] = useState<
    Record<string, Annotation>
  >({});
  const hasAnnotationDrafts = Object.keys(annotationDrafts).length > 0;
  const [remove, setRemove] = useState<Asset | null>(null);
  const [prompt, setPrompt] = useState(
    '檢查金屬表面刮痕，我有一張正常品照片，希望看見異常位置。',
  );
  const [method, setMethod] = useState('auto');
  const [plan, setPlan] = useState<Plan | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [previewJob, setPreviewJob] = useState<Job | null>(null);
  const [report, setReport] = useState<Report | null>(null);
  const [threshold, setThreshold] = useState(0.1);
  const [area, setArea] = useState(30);
  const [filter, setFilter] = useState('all');
  const [resultImage, setResultImage] = useState('');
  const [view, setView] = useState('overlay');
  const [history, setHistory] = useState<Flow[]>([]);
  const uploadRef = useRef<HTMLInputElement>(null);
  const folderRef = useRef<HTMLInputElement>(null);
  const executionLock = useRef(false);
  const [uploadProgress, setUploadProgress] = useState('');
  const importRef = useRef<HTMLInputElement>(null);
  const { screenToFlowPosition, fitView, zoomTo } = useReactFlow();
  const asset = project?.images.find((i) => i.id === selectedImage);
  const goldenAsset = project?.images.find((i) => i.id === project.golden_id);
  const node = flow.nodes.find((n) => n.id === selected);
  const previewRunning =
    !!previewJob && ['queued', 'running'].includes(previewJob.status);
  const running =
    job?.status === 'queued' || job?.status === 'running' || previewRunning;
  const flowMethod = flow.nodes.find((n) =>
    ['dinov3', 'pixel_compare', 'classifier', 'detector'].includes(n.data.kind),
  )?.data.kind;
  const calibrationMode = (job?.method || flowMethod) === 'dinov3';
  function previewSignature(p: Project, f: Flow) {
    return JSON.stringify({
      golden: p.golden_id,
      roi: p.roi,
      template: p.template_roi,
      threshold: p.threshold,
      area: p.min_area,
      nodes: f.nodes.map((n) => ({
        id: n.id,
        kind: n.data.kind,
        size: n.data.size ?? 256,
        match: n.data.match_threshold ?? 0.7,
        confidence: n.data.confidence ?? 0.25,
        classes: n.data.class_names ?? [],
        normal: n.data.normal_classes ?? ['OK', 'normal'],
        count: n.data.expected_count ?? -1,
        decisionEnabled: n.data.decision_enabled ?? true,
      })),
      edges: f.edges.map((e) => ({ source: e.source, target: e.target })),
    });
  }
  const previewStale =
    !!previewJob &&
    !!project &&
    (previewSignature(project, flow) !==
      previewSignature(previewJob.snapshot, previewJob.snapshot.workflow) ||
      (!!previewJob.node_outputs?.length &&
        previewJob.node_outputs[0].kind !== 'reference' &&
        previewJob.node_outputs[0].image_id !== selectedImage));
  const notify = (text: string) => {
    setMessage(text);
    setError('');
  };
  async function action(fn: () => Promise<void>) {
    setBusy(true);
    setError('');
    try {
      await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }
  const accept = useCallback((p: Project) => {
    p = { ...p, jobs: (p.jobs || []).filter((j) => j.split !== 'preview') };
    setProject(p);
    setFlow(p.workflow);
    setDirty(false);
    setThreshold(p.threshold);
    setArea(p.min_area);
  }, []);
  async function refresh(pid: string) {
    const p = await api<Project>('/projects/' + pid);
    accept(p);
    setProjects(await api<Project[]>('/projects'));
    return p;
  }
  async function openProject(pid: string) {
    await action(async () => {
      const p = await refresh(pid);
      setSelectedImage(p.images[0]?.id || '');
      setSelected(null);
      setJob(p.jobs.find((j) => j.split !== 'preview') || null);
      setReport(null);
      setPlan(null);
      setPreviewJob(null);
      setHistory([]);
      setTimeout(
        () => fitView({ minZoom: 0.65, maxZoom: 1, padding: 0.16 }),
        100,
      );
    });
  }
  useEffect(() => {
    void action(async () => {
      const [h, ps] = await Promise.all([
        api<typeof health>('/health'),
        api<Project[]>('/projects'),
      ]);
      setHealth(h);
      setProjects(ps);
      if (ps.length) {
        const p = await api<Project>('/projects/' + ps[0].id);
        accept(p);
        setSelectedImage(p.images[0]?.id || '');
        setJob(p.jobs.find((j) => j.split !== 'preview') || null);
      }
    });
  }, [accept]);
  useEffect(() => {
    if (!dirty && !hasAnnotationDrafts) return;
    const warn = (e: BeforeUnloadEvent) => {
      e.preventDefault();
    };
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [dirty, hasAnnotationDrafts]);
  const save = async () => {
    if (!project) throw Error('請先新增專案');
    const p = await api<Project>('/projects/' + project.id, 'PUT', {
      ...project,
      workflow: flow,
    });
    const merged = { ...project, ...p };
    setProject(merged);
    setDirty(false);
    return merged;
  };
  function snapshot() {
    setHistory((previous) => [...previous.slice(-19), structuredClone(flow)]);
  }
  function updateFlow(f: Flow) {
    snapshot();
    setFlow(f);
    setDirty(true);
  }
  function updateProject(p: Partial<Project>) {
    if (project) {
      setProject({ ...project, ...p });
      setDirty(true);
    }
  }
  function selectNode(id: string) {
    setSelected(id);
    setFlow((f) => ({
      ...f,
      nodes: f.nodes.map((n) => ({ ...n, selected: n.id === id })),
    }));
  }
  function nodeChanges(changes: NodeChange<InspectNode>[]) {
    const selection = changes.find((c) => c.type === 'select' && c.selected);
    if (selection?.type === 'select') setSelected(selection.id);
    if (changes.some((c) => c.type === 'remove')) snapshot();
    setFlow((f) => ({ ...f, nodes: applyNodeChanges(changes, f.nodes) }));
    if (changes.some((c) => c.type !== 'select' && c.type !== 'dimensions'))
      setDirty(true);
  }
  function edgeChanges(changes: EdgeChange[]) {
    if (changes.some((c) => c.type === 'remove')) snapshot();
    setFlow((f) => ({ ...f, edges: applyEdgeChanges(changes, f.edges) }));
    if (changes.some((c) => c.type !== 'select')) setDirty(true);
  }
  function addNode(
    kind: Kind,
    position = {
      x: 80 + flow.nodes.length * 25,
      y: 70 + flow.nodes.length * 40,
    },
  ) {
    updateFlow({
      ...flow,
      nodes: [
        ...flow.nodes,
        {
          id: crypto.randomUUID(),
          type: 'inspection',
          position,
          data: { kind, label: labels[kind], size: 256, match_threshold: 0.7 },
        },
      ],
    });
  }
  async function generate() {
    if (!project) return;
    await action(async () => {
      await save();
      const p = await api<Plan>('/projects/' + project.id + '/plan', 'POST', {
        prompt,
        method,
      });
      setPlan(p);
      notify('建議流程已產生。套用後仍可拖拉修改。');
    });
  }
  async function uploadImages(files: File[]) {
    if (!project || busy || running || !files.length) return;
    const images = files.filter((file) =>
      /\.(png|jpe?g|webp)$/i.test(file.name),
    );
    if (!images.length) {
      setError('找不到支援的圖片，請選擇 PNG、JPEG 或 WebP。');
      return;
    }
    await action(async () => {
      try {
        await save();
        const ids: string[] = [];
        const failures: string[] = [];
        for (const [index, file] of images.entries()) {
          setUploadProgress(
            `匯入 ${index + 1} / ${images.length}：${file.name}`,
          );
          try {
            const form = new FormData();
            form.append('file', file);
            const added = await api<{ id: string }>(
              '/projects/' + project.id + '/images',
              'POST',
              form,
            );
            ids.push(added.id);
          } catch (err) {
            failures.push(
              `${file.name}：${err instanceof Error ? err.message : String(err)}`,
            );
          }
        }
        await refresh(project.id);
        if (ids.length) setSelectedImage(ids[0]);
        notify(
          `已匯入 ${ids.length} 張圖片${files.length > images.length ? `，略過 ${files.length - images.length} 個非支援檔案` : ''}`,
        );
        if (failures.length) setError(failures.join('；'));
      } finally {
        setUploadProgress('');
      }
    });
  }
  async function runUntil(target_id: string) {
    selectNode(target_id);
    if (!project || busy || running || executionLock.current) return;
    if (
      !selectedImage &&
      flow.nodes.find((n) => n.id === target_id)?.data.kind !== 'reference'
    ) {
      if (flow.nodes.find((n) => n.id === target_id)?.data.kind === 'input')
        uploadRef.current?.click();
      else setError('請先在影像輸入節點上傳圖片或資料夾，再按「執行」。');
      return;
    }
    executionLock.current = true;
    try {
      await action(async () => {
        await save();
        const j = await api<Job>('/projects/' + project.id + '/run', 'POST', {
          target_id,
          image_id: selectedImage,
        });
        setPreviewJob(j);
        notify(
          flow.nodes.find((n) => n.id === target_id)?.data.kind === 'reference'
            ? '正在準備正常參考 ROI，不執行待測路徑或模型。'
            : '執行指定節點所需的上游，輸出將逐步出現。',
        );
      });
    } finally {
      executionLock.current = false;
    }
  }
  useEffect(() => {
    if (!previewJob || !previewRunning) return;
    let disposed = false;
    const timer = setInterval(() => {
      void api<Job>('/jobs/' + previewJob.id)
        .then((j) => {
          if (disposed) return;
          setPreviewJob(j);
          if (j.status === 'failed') setError(j.error || '節點執行失敗');
          const failed = j.results.find((r) => r.error);
          if (failed) setError(failed.error || '節點執行失敗');
        })
        .catch((e) => {
          if (!disposed) setError(e.message);
        });
    }, 400);
    return () => {
      disposed = true;
      clearInterval(timer);
    };
  }, [previewJob?.id, previewRunning]);
  async function run(split = 'calibration') {
    if (hasAnnotationDrafts) {
      setError('請先保存標註草稿，再進行批次評估。');
      setTab('data');
      return;
    }
    if (!project) return;
    await action(async () => {
      await save();
      const j = await api<Job>('/projects/' + project.id + '/run', 'POST', {
        split,
      });
      setJob(j);
      setProject((p) =>
        p ? { ...p, jobs: [j, ...p.jobs.filter((old) => old.id !== j.id)] } : p,
      );
      setThreshold(j.snapshot.threshold);
      setArea(j.snapshot.min_area);
      setReport(null);
      setTab('results');
      notify('正在執行。每張圖片會保留判定或具體失敗原因。');
    });
  }
  useEffect(() => {
    if (!job || !['queued', 'running'].includes(job.status)) return;
    let disposed = false;
    const timer = setInterval(() => {
      void api<Job>('/jobs/' + job.id)
        .then((j) => {
          if (disposed) return;
          setJob(j);
          if (!['queued', 'running'].includes(j.status))
            setProject((p) =>
              p
                ? {
                    ...p,
                    jobs: [j, ...p.jobs.filter((old) => old.id !== j.id)],
                  }
                : p,
            );
          if (j.status === 'failed') setError(j.error || '執行失敗');
        })
        .catch((e) => {
          if (!disposed) setError(String(e));
        });
    }, 700);
    return () => {
      disposed = true;
      clearInterval(timer);
    };
  }, [job?.id, running]);
  useEffect(() => {
    if (!job || job.status !== 'completed') {
      setReport(null);
      return;
    }
    const controller = new AbortController();
    const timer = setTimeout(() => {
      void api<Report>(
        '/jobs/' + job.id + '/evaluate',
        'POST',
        { threshold, min_area: area },
        controller.signal,
      )
        .then((r) => {
          setReport(r);
          setResultImage((current) =>
            r.results.some((i) => i.image_id === current)
              ? current
              : r.results[0]?.image_id || '',
          );
        })
        .catch((e) => {
          if (e.name !== 'AbortError') {
            setReport(null);
            setError(e.message);
          }
        });
    }, 200);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [job, threshold, area, project?.revision]);
  // Progressive WebMCP: same project/flow state as the visible editor, no hidden persistence.
  useEffect(() => {
    type Context = {
      registerTool: (tool: object, options: { signal: AbortSignal }) => unknown;
    };
    const context = (document as Document & { modelContext?: Context })
      .modelContext;
    if (!context) return;
    const lifecycle = new AbortController();
    const tools = [
      {
        name: 'inspectflow_read_project',
        description: 'Read the current project and its draft workflow.',
        inputSchema: {
          type: 'object',
          properties: {},
          additionalProperties: false,
        },
        annotations: { readOnlyHint: true },
        execute: () => ({ project: project?.name, workflow: flow, dirty }),
      },
      {
        name: 'inspectflow_stage_template',
        description:
          'Stage an editable inspection template in the visible canvas. Does not save or run it.',
        inputSchema: {
          type: 'object',
          properties: {
            method: {
              type: 'string',
              enum: ['dinov3', 'pixel_compare', 'detector', 'classifier'],
            },
          },
          required: ['method'],
          additionalProperties: false,
        },
        annotations: { readOnlyHint: false },
        execute: async (input: unknown) => {
          const m = (input as { method?: string })?.method;
          if (
            !project ||
            !m ||
            !methodOptions.some((o) => o.value === m && m !== 'auto')
          )
            throw Error('Invalid project or method');
          const p = await api<Plan>(
            '/projects/' + project.id + '/plan',
            'POST',
            { prompt: '建立指定模板', method: m },
          );
          updateFlow(p.workflow);
          setTab('flow');
          return { staged: true, saved: false };
        },
      },
    ];
    for (const tool of tools) {
      try {
        Promise.resolve(
          context.registerTool(tool, { signal: lifecycle.signal }),
        ).catch(() => {});
      } catch {}
    }
    return () => lifecycle.abort();
  }, [project?.id, flow, dirty]);
  const result = (report?.results || job?.results || []).find(
    (r) => r.image_id === resultImage,
  );
  const filtered = (report?.results || job?.results || []).filter(
    (r) =>
      filter === 'all' ||
      (filter === 'missed' && r.actual === 'NG' && r.decision === 'OK') ||
      (filter === 'false_positive' &&
        r.actual === 'OK' &&
        r.decision === 'NG') ||
      (filter === 'unknown' && r.decision === 'UNKNOWN'),
  );
  return (
    <main className="studio">
      <input
        hidden
        ref={uploadRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        multiple
        onChange={(event) => {
          const files = Array.from(event.target.files || []);
          event.target.value = '';
          void uploadImages(files);
        }}
      />
      <input
        hidden
        ref={folderRef}
        type="file"
        multiple
        {...{ webkitdirectory: '', directory: '' }}
        onChange={(event) => {
          const files = Array.from(event.target.files || []);
          event.target.value = '';
          void uploadImages(files);
        }}
      />
      <header className="topbar">
        <div className="brand">
          <ScanLine /> InspectFlow <span>AI</span>
        </div>
        <div className="top-status">
          <i className={health ? 'online' : ''} />
          {health ? '本機服務已連線' : '等待本機服務'}
          <span className="local-badge">本機工作站</span>
        </div>
      </header>
      <div className="workspace-title">
        <div>
          <div className="project-title">
            <h1>{project?.name || '建立你的第一個檢測專案'}</h1>
            {dirty && <span className="unsaved">流程未儲存</span>}
            {hasAnnotationDrafts && (
              <StudioButton className="unsaved" onClick={() => setTab('data')}>
                標註草稿 {Object.keys(annotationDrafts).length} 張
              </StudioButton>
            )}
          </div>
        </div>
        <div className="toolbar">
          {projects.length > 0 && (
            <Choice
              label="切換專案"
              value={project?.id || ''}
              disabled={busy || dirty || hasAnnotationDrafts}
              onChange={openProject}
              options={projects.map((p) => ({ value: p.id, label: p.name }))}
            />
          )}
          <StudioButton
            className="secondary"
            onClick={() => setShowCreate(!showCreate)}
            disabled={dirty || busy || hasAnnotationDrafts}
          >
            <Plus size={16} />
            新增專案
          </StudioButton>
          {project && (
            <StudioButton
              className="primary"
              busy={busy}
              disabled={busy}
              onClick={() =>
                action(async () => {
                  await save();
                  notify('專案與流程已儲存');
                })
              }
            >
              <Save size={16} />
              儲存專案
            </StudioButton>
          )}
        </div>
      </div>
      {(showCreate || !project) && (
        <form
          className="create-form"
          onSubmit={(e) => {
            e.preventDefault();
            void action(async () => {
              const p = await api<Project>('/projects', 'POST', {
                name: name.trim() || '我的檢測專案',
              });
              accept(p);
              setProjects(await api<Project[]>('/projects'));
              setShowCreate(false);
              setName('');
              setJob(null);
              setSelectedImage('');
              setPlan(null);
              setReport(null);
              setHistory([]);
            });
          }}
        >
          <label>
            專案名稱
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="例如：金屬零件表面檢查"
              maxLength={100}
            />
          </label>
          <StudioButton className="primary" disabled={busy}>
            建立空白專案
          </StudioButton>
        </form>
      )}
      {(error || message) && (
        <div
          className={`feedback ${error ? 'error' : 'success'}`}
          role={error ? 'alert' : 'status'}
        >
          {error ? <AlertTriangle size={17} /> : <CheckCircle2 size={17} />}
          <span>{error || message}</span>
          <StudioButton
            aria-label="關閉訊息"
            onClick={() => {
              setError('');
              setMessage('');
            }}
          >
            ×
          </StudioButton>
        </div>
      )}
      {project && (
        <>
          <Tabs
            value={tab}
            onValueChange={(v) => setTab(String(v))}
            className="navigation"
          >
            <TabsList variant="line">
              <TabsTrigger value="flow">
                <Workflow />
                流程建置
              </TabsTrigger>
              <TabsTrigger value="data">
                <Images />
                資料與標記 <span>{project.images.length}</span>
              </TabsTrigger>
              <TabsTrigger value="results">
                <SlidersHorizontal />
                試跑與校準
              </TabsTrigger>
              <TabsTrigger value="settings">
                <Settings2 />
                模型與設定
              </TabsTrigger>
            </TabsList>
          </Tabs>
          {tab === 'flow' && (
            <div className="work-grid">
              <WorkflowPresets
                selected={flowMethod}
                disabled={busy || running}
                onSelect={(kind) =>
                  action(async () => {
                    updateFlow(await api<Flow>('/templates/' + kind));
                    setSelected(null);
                    setTimeout(
                      () =>
                        fitView({ minZoom: 0.65, maxZoom: 1, padding: 0.16 }),
                      100,
                    );
                    notify('已套用流程範本');
                  })
                }
              />
              <aside className="panel palette">
                <h2>節點工具</h2>

                <div className="palette-items">
                  {(Object.keys(labels) as Kind[]).map((k) => (
                    <StudioButton
                      draggable
                      onDragStart={(e) =>
                        e.dataTransfer.setData('inspectflow/kind', k)
                      }
                      className={`palette-item ${k === 'dinov3' ? 'dino' : ''}`}
                      key={k}
                      onClick={() => addNode(k)}
                    >
                      <NodeIcon kind={k} size={16} />
                      <span>{labels[k]}</span>
                      <Plus size={14} aria-hidden />
                    </StudioButton>
                  ))}
                </div>
              </aside>
              <section className="flow-center">
                {flowMethod === 'dinov3' && (
                  <details className="panel flow-guide">
                    <summary>
                      正常參考設定
                      <span>
                        {project.golden_id ? '已選取參考圖' : '待選取參考圖'}
                      </span>
                    </summary>
                    <p className="muted">
                      待測圖 → 定位／ROI → DINOv3 差異圖 → threshold／面積 →
                      結果。正常參考圖從另一個來源輸入 DINOv3。
                    </p>
                    <div className="toolbar">
                      <StudioButton
                        className="secondary"
                        onClick={() => setTab('data')}
                      >
                        準備與標註資料
                      </StudioButton>
                      {!flow.nodes.some((n) => n.data.kind === 'reference') && (
                        <StudioButton
                          className="primary"
                          disabled={busy || running}
                          onClick={() => {
                            const model = flow.nodes.find(
                              (n) => n.data.kind === 'dinov3',
                            );
                            if (!model) return;
                            const id = crypto.randomUUID();
                            updateFlow({
                              nodes: [
                                ...flow.nodes,
                                {
                                  id,
                                  type: 'inspection',
                                  position: {
                                    x: model.position.x - 310,
                                    y: model.position.y - 200,
                                  },
                                  data: {
                                    kind: 'reference',
                                    label: labels.reference,
                                  },
                                },
                              ],
                              edges: [
                                ...flow.edges,
                                {
                                  id: crypto.randomUUID(),
                                  source: id,
                                  target: model.id,
                                  targetHandle: 'reference',
                                },
                              ],
                            });
                            selectNode(id);
                            setTimeout(
                              () =>
                                fitView({
                                  minZoom: 0.65,
                                  maxZoom: 1,
                                  padding: 0.16,
                                }),
                              100,
                            );
                          }}
                        >
                          補上正常參考節點
                        </StudioButton>
                      )}
                    </div>
                    <p className="muted">
                      {project.golden_id
                        ? '✓ 已選正常參考'
                        : '待完成：選擇正常 Golden'}{' '}
                      ·{' '}
                      {health?.dinov3.configured
                        ? '已設定模型檔案'
                        : '待完成：安裝 DINOv3 權重'}{' '}
                      ·{' '}
                      {project.calibration
                        ? '已有校準紀錄'
                        : '正式測試前需完成門檻校準'}
                    </p>
                  </details>
                )}
                <div className="canvas-toolbar">
                  <div>
                    <Workflow size={17} />
                    流程畫布
                    <span className="canvas-count">
                      {flow.nodes.length} 個節點
                    </span>
                  </div>
                  <div className="toolbar">
                    <StudioButton
                      className="text-button"
                      aria-label="縮放至實際大小"
                      onClick={() => zoomTo(1)}
                    >
                      100%
                    </StudioButton>
                    <StudioButton
                      className="text-button"
                      onClick={() => fitView({ padding: 0.16 })}
                    >
                      全覽
                    </StudioButton>

                    <StudioButton
                      className="text-button"
                      disabled={!history.length}
                      onClick={() => {
                        const f = history.at(-1);
                        setHistory((previous) => previous.slice(0, -1));
                        if (f) {
                          setFlow(f);
                          setDirty(true);
                        }
                      }}
                    >
                      <Undo2 size={15} />
                      復原
                    </StudioButton>
                    <StudioButton
                      className="secondary"
                      onClick={() =>
                        action(async () => {
                          const r = await api<{ executable: boolean }>(
                            '/validate',
                            'POST',
                            flow,
                          );
                          notify(
                            r.executable
                              ? '連線與資料型態正確，可以準備資料試跑'
                              : '流程結構正確；請另確認本機模型已設定',
                          );
                        })
                      }
                    >
                      檢查流程
                    </StudioButton>
                  </div>
                </div>
                <div
                  className="canvas-panel"
                  onDragOver={(e) => {
                    e.preventDefault();
                    e.dataTransfer.dropEffect = 'move';
                  }}
                  onDrop={(e) => {
                    e.preventDefault();
                    const k = e.dataTransfer.getData(
                      'inspectflow/kind',
                    ) as Kind;
                    if (k in labels)
                      addNode(
                        k,
                        screenToFlowPosition({ x: e.clientX, y: e.clientY }),
                      );
                  }}
                >
                  <NodeExecutionContext.Provider
                    value={{
                      run: runUntil,
                      running: busy || running,
                      show: (id) => {
                        selectNode(id);
                        setShowNodeOutput(true);
                      },
                      canRun: !!selectedImage,
                      canRunReference: !!project.golden_id,
                    }}
                  >
                    <ReactFlow
                      colorMode="dark"
                      fitViewOptions={{
                        padding: 0.16,
                        minZoom: 0.65,
                        maxZoom: 1,
                      }}
                      nodes={flow.nodes}
                      edges={flow.edges}
                      nodeTypes={nodeTypes}
                      onNodesChange={nodeChanges}
                      onEdgesChange={edgeChanges}
                      onNodeDragStart={snapshot}
                      isValidConnection={(c) => {
                        const source = flow.nodes.find(
                          (n) => n.id === c.source,
                        );
                        const target = flow.nodes.find(
                          (n) => n.id === c.target,
                        );
                        if (
                          !source ||
                          !target ||
                          source.id === target.id ||
                          flow.edges.some((e) => e.source === source.id)
                        )
                          return false;
                        if (source.data.kind === 'reference')
                          return (
                            target.data.kind === 'dinov3' &&
                            c.targetHandle === 'reference' &&
                            !flow.edges.some(
                              (e) =>
                                e.target === target.id &&
                                flow.nodes.find((n) => n.id === e.source)?.data
                                  .kind === 'reference',
                            )
                          );
                        if (
                          c.targetHandle === 'reference' ||
                          ['input', 'reference'].includes(target.data.kind)
                        )
                          return false;
                        if (
                          flow.edges.some(
                            (e) =>
                              e.target === target.id &&
                              flow.nodes.find((n) => n.id === e.source)?.data
                                .kind !== 'reference',
                          )
                        )
                          return false;
                        const pending = [target.id];
                        const seen = new Set<string>();
                        while (pending.length) {
                          const id = pending.pop()!;
                          if (id === source.id) return false;
                          if (seen.has(id)) continue;
                          seen.add(id);
                          pending.push(
                            ...flow.edges
                              .filter((e) => e.source === id)
                              .map((e) => e.target),
                          );
                        }
                        return true;
                      }}
                      onConnect={(c: Connection) =>
                        updateFlow({ ...flow, edges: addEdge(c, flow.edges) })
                      }
                      onNodeClick={(_, n) => selectNode(n.id)}
                      onPaneClick={() => setSelected(null)}
                      fitView
                      minZoom={0.3}
                      maxZoom={1.8}
                      deleteKeyCode={['Backspace', 'Delete']}
                    >
                      <Background gap={22} color="var(--border)" />
                      <Controls />
                      <MiniMap nodeColor="var(--champagne)" pannable zoomable />
                    </ReactFlow>
                  </NodeExecutionContext.Provider>
                </div>
                <div className="panel preview-picker">
                  <label>
                    試跑圖片
                    <Choice
                      label="節點試跑圖片"
                      value={selectedImage}
                      onChange={setSelectedImage}
                      options={project.images.map((i) => ({
                        value: i.id,
                        label: i.name,
                      }))}
                    />
                  </label>
                  {previewJob && (
                    <p>
                      {previewJob.status === 'running' ||
                      previewJob.status === 'queued'
                        ? '節點執行中'
                        : previewJob.status === 'failed'
                          ? '節點執行失敗'
                          : '節點執行已結束'}{' '}
                      · 已完成 {previewJob.node_outputs?.length || 0} 個節點{' '}
                      {previewStale ? '· 輸出已過期，請重新執行' : ''}
                    </p>
                  )}
                  <StudioButton
                    className="primary"
                    busy={previewRunning}
                    disabled={
                      busy ||
                      running ||
                      !selectedImage ||
                      !flow.nodes.some((n) => n.data.kind === 'result')
                    }
                    onClick={() => {
                      const last = flow.nodes.find(
                        (n) => n.data.kind === 'result',
                      );
                      if (last) void runUntil(last.id);
                    }}
                  >
                    <Play size={16} />
                    執行完整流程
                  </StudioButton>
                  {previewJob?.results.map((item) => (
                    <div key={item.image_id}>
                      <p>
                        {item.name} ·{' '}
                        {item.decision === 'UNSCORED'
                          ? '僅辨識／尚未評分'
                          : item.decision}
                        {item.predicted_class
                          ? ` · ${item.predicted_class} (${((item.confidence || 0) * 100).toFixed(1)}%)`
                          : ''}
                        {item.error ? ` · ${item.error}` : ''}
                        {item.detections
                          ? ` · 偵測 ${item.detections.length} 個物件`
                          : ''}
                      </p>
                      {item.overlay && (
                        // Local job images are generated dynamically and should bypass image optimization.
                        // eslint-disable-next-line next/no-img-element
                        <img
                          src={item.overlay}
                          alt="單張完整流程結果"
                          style={{
                            maxWidth: '100%',
                            maxHeight: 360,
                            objectFit: 'contain',
                          }}
                        />
                      )}
                    </div>
                  ))}
                  {previewRunning && (
                    <StudioButton
                      className="secondary"
                      onClick={() =>
                        action(async () => {
                          setPreviewJob(
                            await api<Job>(
                              '/jobs/' + previewJob!.id + '/cancel',
                              'POST',
                            ),
                          );
                        })
                      }
                    >
                      取消節點試跑
                    </StudioButton>
                  )}
                </div>
                <div className="readiness">
                  <span className="step-dot">2</span>
                  <div>
                    <strong>
                      {project.golden_id
                        ? 'Golden 已選取'
                        : ['classifier', 'detector'].includes(flowMethod || '')
                          ? '分類／偵測不需 Golden（定位除外）'
                          : '先選一張正常品'}
                    </strong>
                    <p>
                      {project.golden_id
                        ? '到 ROI 節點設定檢查區域，並在資料工作區標註校準圖片。'
                        : '先上傳圖片並設定 ROI；只有參考比對或模板定位需要 Golden。'}
                    </p>
                  </div>
                  <StudioButton
                    className="secondary"
                    onClick={() => setTab('data')}
                  >
                    準備資料
                    <ArrowRight size={15} />
                  </StudioButton>
                  <StudioButton
                    className="primary"
                    disabled={busy || running || !project.images.length}
                    onClick={() => run()}
                  >
                    <Play size={16} />
                    試跑校準集
                  </StudioButton>
                </div>
              </section>
              <aside
                className="panel node-inspector"
                aria-label="節點設定與輸出"
              >
                <div className="inspector-heading">
                  <Settings2 size={18} />
                  <span>節點設定</span>
                </div>
                {node && (
                  <div className="node-settings" key={node.id}>
                    <h2>{labels[node.data.kind]}</h2>
                    <details className="node-specification">
                      <summary>節點規格</summary>
                      <p className="muted">
                        {nodeContracts[node.data.kind].description}
                      </p>
                      <dl className="node-contract">
                        <dt>輸入</dt>
                        <dd>{nodeContracts[node.data.kind].input}</dd>
                        <dt>輸出</dt>
                        <dd>{nodeContracts[node.data.kind].output}</dd>
                        <dt>連接來源</dt>
                        <dd>
                          {flow.edges
                            .filter((e) => e.target === node.id)
                            .map((e) => {
                              const source = flow.nodes.find(
                                (n) => n.id === e.source,
                              );
                              return source ? (
                                <StudioButton
                                  className="text-button"
                                  key={e.id}
                                  onClick={() => selectNode(source.id)}
                                >
                                  {labels[source.data.kind]}
                                </StudioButton>
                              ) : null;
                            })}
                          {!flow.edges.some((e) => e.target === node.id) &&
                            '資料來源節點'}
                        </dd>
                      </dl>
                    </details>
                    {node.data.kind === 'reference' && (
                      <>
                        <StudioButton
                          className="secondary full"
                          onClick={() => setTab('data')}
                        >
                          上傳／標註正常參考圖
                        </StudioButton>
                        {goldenAsset && (
                          <p className="muted">
                            目前參考：{goldenAsset.name} · {goldenAsset.width} ×{' '}
                            {goldenAsset.height}
                          </p>
                        )}
                      </>
                    )}
                    {node.data.kind === 'dinov3' && (
                      <p className="muted">
                        {health?.dinov3.message || '正在讀取 DINOv3 模型狀態'}
                      </p>
                    )}
                    {node.data.kind === 'input' && (
                      <>
                        <div className="inspector-actions">
                          <StudioButton
                            className="primary"
                            disabled={busy || running}
                            onClick={() => uploadRef.current?.click()}
                          >
                            <Upload size={16} />
                            上傳圖片
                          </StudioButton>
                          <StudioButton
                            className="secondary"
                            disabled={busy || running}
                            onClick={() => folderRef.current?.click()}
                          >
                            上傳資料夾
                          </StudioButton>
                        </div>
                        {uploadProgress && (
                          <output aria-live="polite">{uploadProgress}</output>
                        )}
                        <p className="muted">
                          PNG、JPEG、WebP · 已上傳 {project.images.length} 張
                        </p>
                        <label htmlFor="input-node-image">
                          試跑圖片
                          <Choice
                            id="input-node-image"
                            label="影像輸入試跑圖片"
                            value={selectedImage}
                            onChange={setSelectedImage}
                            options={project.images.map((i) => ({
                              value: i.id,
                              label: i.name,
                            }))}
                          />
                        </label>
                        {asset && (
                          // Uploaded local assets should bypass image optimization.
                          // eslint-disable-next-line next/no-img-element
                          <img
                            className="inspector-image"
                            src={asset.url}
                            alt={asset.name}
                          />
                        )}
                      </>
                    )}
                    {node.data.kind === 'threshold' && (
                      <>
                        <ThresholdTuner
                          key={project.id}
                          project={project}
                          disabled={busy || running || hasAnnotationDrafts}
                          prepare={save}
                          onSaved={accept}
                        />
                        <label>
                          異常門檻（threshold）
                          <b>{project.threshold.toFixed(3)}</b>
                          <Slider
                            aria-label="節點異常門檻"
                            value={[project.threshold]}
                            min={0}
                            max={1}
                            step={0.001}
                            disabled={busy || running}
                            onValueChange={(v) =>
                              updateProject({
                                threshold: Array.isArray(v) ? v[0] : v,
                              })
                            }
                          />
                          <input
                            aria-label="節點異常門檻數值"
                            type="number"
                            min="0"
                            max="1"
                            step="0.001"
                            value={project.threshold}
                            disabled={busy || running}
                            onChange={(e) =>
                              updateProject({
                                threshold: Math.min(
                                  1,
                                  Math.max(0, Number(e.target.value)),
                                ),
                              })
                            }
                          />
                        </label>
                        <label>
                          最小異常連通區（ROI 像素）
                          <input
                            type="number"
                            min="1"
                            max="10000000"
                            step="1"
                            value={project.min_area}
                            disabled={busy || running}
                            onChange={(e) =>
                              updateProject({
                                min_area: Math.max(
                                  1,
                                  Math.min(
                                    10000000,
                                    Math.round(Number(e.target.value)),
                                  ),
                                ),
                              })
                            }
                          />
                        </label>
                        <p className="muted">
                          差異分數不是瑕疵機率。開啟選圖視窗可比較 anomaly
                          map，拖動門檻即時查看判定。
                        </p>
                      </>
                    )}
                    {['reference', 'align', 'dinov3', 'pixel_compare'].includes(
                      node.data.kind,
                    ) && (
                      <label htmlFor="node-golden-image">
                        正常參考圖（Golden）
                        <Choice
                          id="node-golden-image"
                          label="節點正常參考圖"
                          value={project.golden_id || ''}
                          onChange={(v) =>
                            updateProject({ golden_id: v || null })
                          }
                          options={[
                            { value: '', label: '尚未選擇' },
                            ...project.images
                              .filter(
                                (i) =>
                                  i.annotation.label === 'OK' &&
                                  i.annotation.split === 'reference',
                              )
                              .map((i) => ({
                                value: i.id,
                                label: i.name,
                              })),
                          ]}
                        />
                      </label>
                    )}
                    {['detector', 'classifier'].includes(node.data.kind) && (
                      <>
                        <p className="muted">
                          {health?.[node.data.kind as 'detector' | 'classifier']
                            .message || '尚未取得模型狀態'}
                        </p>
                        <StudioButton
                          className="secondary full"
                          onClick={() => setTab('settings')}
                        >
                          開啟模型設定
                        </StudioButton>
                      </>
                    )}
                    {node.data.kind === 'result' && (
                      <p className="muted">
                        彙整上游判定與檢測影像。按「顯示」檢視此節點輸出。
                      </p>
                    )}

                    {(node.data.kind === 'dinov3' ||
                      node.data.kind === 'preprocess') && (
                      <label>
                        模型輸入尺寸
                        <Choice
                          label="模型輸入尺寸"
                          value={String(node.data.size || 256)}
                          options={[128, 256, 384, 512, 768].map((n) => ({
                            value: String(n),
                            label: `${n} × ${n}`,
                          }))}
                          onChange={(v) =>
                            updateFlow({
                              ...flow,
                              nodes: flow.nodes.map((n) =>
                                n.id === node.id
                                  ? {
                                      ...n,
                                      data: { ...n.data, size: Number(v) },
                                    }
                                  : n,
                              ),
                            })
                          }
                        />
                      </label>
                    )}
                    {node.data.kind === 'align' && (
                      <label>
                        定位成功門檻
                        <input
                          type="number"
                          min="0"
                          max="1"
                          step="0.05"
                          value={node.data.match_threshold ?? 0.7}
                          onChange={(e) =>
                            updateFlow({
                              ...flow,
                              nodes: flow.nodes.map((n) =>
                                n.id === node.id
                                  ? {
                                      ...n,
                                      data: {
                                        ...n.data,
                                        match_threshold: Number(e.target.value),
                                      },
                                    }
                                  : n,
                              ),
                            })
                          }
                        />
                      </label>
                    )}
                    {['crop', 'align'].includes(node.data.kind) && (
                      <>
                        <p className="muted">
                          {node.data.kind === 'crop'
                            ? '拖曳框選要檢查的 ROI 範圍。'
                            : '在正常參考圖上框選定位模板。'}
                        </p>
                        {(
                          node.data.kind === 'align'
                            ? goldenAsset
                            : goldenAsset || asset
                        ) ? (
                          <RegionEditor
                            key={node.id + (project.golden_id || selectedImage)}
                            asset={
                              (node.data.kind === 'align'
                                ? goldenAsset
                                : goldenAsset || asset)!
                            }
                            mode={
                              node.data.kind === 'align' ? 'template' : 'roi'
                            }
                            rect={
                              node.data.kind === 'align'
                                ? project.template_roi
                                : project.roi
                            }
                            onDraw={(r) =>
                              updateProject(
                                node.data.kind === 'align'
                                  ? { template_roi: r }
                                  : { roi: r },
                              )
                            }
                          />
                        ) : (
                          <p className="muted">
                            請先上傳圖片
                            {node.data.kind === 'align'
                              ? '並選擇正常參考圖'
                              : ''}
                            。
                          </p>
                        )}
                      </>
                    )}
                    {['detection_filter', 'classification_decision'].includes(
                      node.data.kind,
                    ) && (
                      <label>
                        最低模型信心（非異常差異門檻）
                        <input
                          type="number"
                          min="0"
                          max="1"
                          step="0.05"
                          value={node.data.confidence ?? 0.25}
                          onChange={(e) =>
                            updateFlow({
                              ...flow,
                              nodes: flow.nodes.map((n) =>
                                n.id === node.id
                                  ? {
                                      ...n,
                                      data: {
                                        ...n.data,
                                        confidence: Number(e.target.value),
                                      },
                                    }
                                  : n,
                              ),
                            })
                          }
                        />
                      </label>
                    )}
                    {node.data.kind === 'detection_filter' && (
                      <label>
                        保留的類別名稱（逗號分隔；留空保留全部）
                        <input
                          key={node.id}
                          defaultValue={(node.data.class_names || []).join(',')}
                          onBlur={(e) =>
                            updateFlow({
                              ...flow,
                              nodes: flow.nodes.map((n) =>
                                n.id === node.id
                                  ? {
                                      ...n,
                                      data: {
                                        ...n.data,
                                        class_names: e.target.value
                                          .split(',')
                                          .map((s) => s.trim())
                                          .filter(Boolean),
                                      },
                                    }
                                  : n,
                              ),
                            })
                          }
                        />
                      </label>
                    )}
                    {['classification_decision', 'detection_decision'].includes(
                      node.data.kind,
                    ) && (
                      <label>
                        <input
                          type="checkbox"
                          checked={node.data.decision_enabled ?? true}
                          onChange={(e) =>
                            updateFlow({
                              ...flow,
                              nodes: flow.nodes.map((n) =>
                                n.id === node.id
                                  ? {
                                      ...n,
                                      data: {
                                        ...n.data,
                                        decision_enabled: e.target.checked,
                                      },
                                    }
                                  : n,
                              ),
                            })
                          }
                        />
                        啟用 OK／NG 品質判定（關閉時只顯示辨識結果）
                      </label>
                    )}
                    {node.data.kind === 'classification_decision' && (
                      <label>
                        合格類別名稱（必須與模型輸出一致）
                        <input
                          key={node.id}
                          defaultValue={(
                            node.data.normal_classes || ['OK', 'normal']
                          ).join(',')}
                          onBlur={(e) =>
                            updateFlow({
                              ...flow,
                              nodes: flow.nodes.map((n) =>
                                n.id === node.id
                                  ? {
                                      ...n,
                                      data: {
                                        ...n.data,
                                        normal_classes: e.target.value
                                          .split(',')
                                          .map((s) => s.trim())
                                          .filter(Boolean),
                                      },
                                    }
                                  : n,
                              ),
                            })
                          }
                        />
                      </label>
                    )}
                    {node.data.kind === 'detection_decision' && (
                      <label>
                        預期物件數量（-1 表示找到任一瑕疵即 NG）
                        <input
                          type="number"
                          min="-1"
                          max="10000"
                          value={node.data.expected_count ?? -1}
                          onChange={(e) =>
                            updateFlow({
                              ...flow,
                              nodes: flow.nodes.map((n) =>
                                n.id === node.id
                                  ? {
                                      ...n,
                                      data: {
                                        ...n.data,
                                        expected_count: Number(e.target.value),
                                      },
                                    }
                                  : n,
                              ),
                            })
                          }
                        />
                      </label>
                    )}
                    <details
                      className="inspector-output"
                      open={showNodeOutput}
                      onToggle={(event) =>
                        setShowNodeOutput(event.currentTarget.open)
                      }
                    >
                      <summary>節點輸出</summary>
                      <NodeOutputPreview
                        key={node.id}
                        output={previewJob?.node_outputs?.find(
                          (o) => o.id === node.id,
                        )}
                        stale={previewStale}
                        running={previewRunning}
                      />
                    </details>
                  </div>
                )}

                {!node && (
                  <p className="muted inspector-empty">選取節點以調整參數</p>
                )}
                <details className="assistant">
                  <summary>流程助手</summary>
                  <div className="assistant-heading">
                    <Sparkles size={21} />
                    <h2>流程助手</h2>
                  </div>
                  <span className="mode-badge">
                    {health?.agent.mode === 'ollama'
                      ? '本機語言模型'
                      : '離線規則模式 · 非 LLM'}
                  </span>

                  <textarea
                    aria-label="檢查需求"
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                  />
                  <label>
                    檢測方案
                    <Choice
                      label="檢測方案"
                      value={method}
                      onChange={setMethod}
                      options={methodOptions}
                    />
                  </label>
                  <StudioButton
                    className="primary full"
                    disabled={busy || !prompt.trim()}
                    onClick={generate}
                  >
                    <Sparkles size={16} />
                    {busy ? '處理中…' : '分析並建立建議'}
                  </StudioButton>
                  {plan && (
                    <div className="plan-result">
                      <h3>建議流程</h3>
                      <div className="plan-chain">
                        {plan.workflow.nodes.map((n) => (
                          <span key={n.id}>{labels[n.data.kind]}</span>
                        ))}
                      </div>
                      <p>{plan.explanation}</p>
                      {plan.observations.map((o) => (
                        <p key={o}>{o}</p>
                      ))}
                      <StudioButton
                        className="secondary full"
                        onClick={() => {
                          updateFlow(plan.workflow);
                          setTimeout(() => fitView(), 50);
                          notify('建議已套用為草稿。檢查後儲存並試跑。');
                        }}
                      >
                        套用到畫布
                      </StudioButton>
                      <h3>下一步</h3>
                      <ol>
                        {plan.todos.map((t) => (
                          <li key={t}>{t}</li>
                        ))}
                      </ol>
                    </div>
                  )}
                </details>
              </aside>
            </div>
          )}
          {tab === 'data' && (
            <AnnotationWorkspace
              project={project}
              selectedId={selectedImage}
              onSelect={setSelectedImage}
              drafts={annotationDrafts}
              onChange={(id, ann) =>
                setAnnotationDrafts((previous) => {
                  const next = { ...previous };
                  if (
                    JSON.stringify(ann) ===
                    JSON.stringify(
                      project.images.find((i) => i.id === id)?.annotation,
                    )
                  )
                    delete next[id];
                  else next[id] = ann;
                  return next;
                })
              }
              onSave={async (id, ann) => {
                let saved = false;
                await action(async () => {
                  await save();
                  await api(
                    '/projects/' + project.id + '/images/' + id,
                    'PUT',
                    ann,
                  );
                  await refresh(project.id);
                  setAnnotationDrafts((previous) => {
                    const next = { ...previous };
                    if (JSON.stringify(next[id]) === JSON.stringify(ann))
                      delete next[id];
                    return next;
                  });
                  notify('標註已儲存；如有既有校準，請重新確認門檻。');
                  saved = true;
                });
                return saved;
              }}
              onGolden={async (id, ann) => {
                await action(async () => {
                  await save();
                  await api(
                    '/projects/' + project.id + '/images/' + id,
                    'PUT',
                    { ...ann, label: 'OK', split: 'reference' },
                  );
                  const p = await api<Project>('/projects/' + project.id);
                  const saved = await api<Project>(
                    '/projects/' + project.id,
                    'PUT',
                    { ...p, golden_id: id },
                  );
                  accept({ ...p, ...saved });
                  setAnnotationDrafts((previous) => {
                    const next = { ...previous };
                    delete next[id];
                    return next;
                  });
                  notify('已設定正常 Golden；待測圖需使用相同取像尺寸。');
                });
              }}
              onRemove={setRemove}
              onUpload={() => uploadRef.current?.click()}
              onFolder={() => folderRef.current?.click()}
              onDemo={() =>
                void action(async () => {
                  await save();
                  const p = await api<Project>(
                    '/projects/' + project.id + '/demo',
                    'POST',
                  );
                  accept(p);
                  setSelectedImage(p.golden_id || '');
                  notify('已載入合成練習資料，使用像素差異（非 AI）。');
                })
              }
              onConfigure={() => {
                const crop = flow.nodes.find((n) => n.data.kind === 'crop');
                if (crop) selectNode(crop.id);
                setTab('flow');
              }}
              busy={busy || running}
              uploadProgress={uploadProgress}
            />
          )}
          {tab === 'results' && (
            <div className="results-layout">
              <aside className="panel calibration">
                <h2>{calibrationMode ? '門檻校準' : '流程試跑與結果'}</h2>
                <p>
                  {calibrationMode
                    ? '門檻越低越敏感。請同時檢查誤判與漏檢，再保存設定。'
                    : '此流程不使用 DINOv3 異常门檻。分類與偵測請在專用節點設定類別、信心及判定規則。'}
                  {dirty ? ' 專案有未儲存變更，請先儲存並重新試跑。' : ''}
                </p>
                <div className="toolbar vertical">
                  <StudioButton
                    className="primary"
                    disabled={busy || running}
                    onClick={() => run('calibration')}
                  >
                    <Play size={16} />
                    試跑校準集
                  </StudioButton>
                  <StudioButton
                    className="secondary"
                    disabled={
                      busy ||
                      running ||
                      (flowMethod === 'dinov3' && !project.calibration)
                    }
                    onClick={() => run('test')}
                  >
                    評估獨立測試集
                  </StudioButton>
                </div>
                {project.jobs.length > 0 && (
                  <label>
                    歷史工作
                    <Choice
                      label="歷史工作"
                      value={job?.id || ''}
                      options={project.jobs.map((j) => ({
                        value: j.id,
                        label: `${j.split === 'test' ? '測試' : j.split === 'tuning' ? '調整樣本' : '校準'} · ${new Date(j.created * 1000).toLocaleTimeString()} · ${j.status}`,
                      }))}
                      onChange={(id) => {
                        const j = project.jobs.find((j) => j.id === id);
                        if (j) {
                          setJob(j);
                          setProject((p) =>
                            p
                              ? {
                                  ...p,
                                  jobs: [
                                    j,
                                    ...p.jobs.filter((old) => old.id !== j.id),
                                  ],
                                }
                              : p,
                          );
                          setThreshold(j.snapshot.threshold);
                          setArea(j.snapshot.min_area);
                        }
                      }}
                    />
                  </label>
                )}
                {job && (
                  <p className="method-note">
                    本次方法：
                    {labels[job.method as Kind] || job.method}
                    <br />
                    {job.split === 'test'
                      ? '獨立測試，門檻鎖定'
                      : job.split === 'tuning'
                        ? '手動挑選的門檻調整樣本，非獨立測試'
                        : calibrationMode
                          ? '校準資料，可調異常門檻'
                          : '驗證資料，使用節點判定規則'}
                  </p>
                )}
                {calibrationMode && (
                  <>
                    <label>
                      差異門檻 <b>{threshold.toFixed(3)}</b>
                      <Slider
                        aria-label="差異門檻"
                        value={[threshold]}
                        min={0}
                        max={1}
                        step={0.001}
                        disabled={job?.split === 'test' || !report}
                        onValueChange={(v) =>
                          setThreshold(Array.isArray(v) ? v[0] : v)
                        }
                      />
                      <input
                        aria-label="差異門檻數值"
                        type="number"
                        min="0"
                        max="1"
                        step="0.001"
                        value={threshold}
                        disabled={job?.split === 'test'}
                        onChange={(e) =>
                          setThreshold(
                            Math.min(1, Math.max(0, Number(e.target.value))),
                          )
                        }
                      />
                    </label>
                    <label>
                      最小異常連通區（ROI 像素）
                      <input
                        type="number"
                        min="1"
                        max="10000000"
                        value={area}
                        disabled={job?.split === 'test'}
                        onChange={(e) =>
                          setArea(
                            Math.max(
                              1,
                              Math.min(10000000, Number(e.target.value)),
                            ),
                          )
                        }
                      />
                    </label>
                    <StudioButton
                      className="primary full"
                      disabled={
                        busy ||
                        dirty ||
                        hasAnnotationDrafts ||
                        !report ||
                        job?.split !== 'calibration'
                      }
                      onClick={() =>
                        action(async () => {
                          if (!job) return;
                          const p = await api<Project>(
                            '/jobs/' + job.id + '/calibrate',
                            'POST',
                            { threshold, min_area: area },
                          );
                          accept(p);
                          notify(
                            '門檻與校準摘要已保存。現在可評估獨立測試集。',
                          );
                        })
                      }
                    >
                      <Save size={16} />
                      確認並保存校準
                    </StudioButton>
                    <p className="muted">
                      差異分數不是瑕疵機率。熱圖固定 0–1
                      色階；滑動門檻只重新計算區域，不重新跑 DINOv3。
                    </p>
                    <div className="legend">
                      <span>差異小 0</span>
                      <i />
                      <span>1 差異大</span>
                    </div>
                  </>
                )}
              </aside>
              <section className="results-main">
                {job && ['queued', 'running'].includes(job.status) && (
                  <div className="panel">
                    <div className="section-row">
                      <h2>
                        正在檢查 {job!.progress} / {job!.total}
                      </h2>
                      <StudioButton
                        className="secondary"
                        onClick={() =>
                          action(async () => {
                            setJob(
                              await api<Job>(
                                '/jobs/' + job!.id + '/cancel',
                                'POST',
                              ),
                            );
                            notify('已要求取消，將於目前圖片完成後停止');
                          })
                        }
                      >
                        取消工作
                      </StudioButton>
                    </div>
                    <Progress value={(job!.progress / job!.total) * 100} />
                  </div>
                )}
                {job?.status === 'failed' && (
                  <div className="notice">試跑未完成：{job.error}</div>
                )}
                {report && (
                  <div className="metrics">
                    <div>
                      <span>正常品誤判</span>
                      <strong>
                        {report.counts.false_positive}
                        <small> / {report.counts.normal}</small>
                      </strong>
                    </div>
                    <div>
                      <span>瑕疵品漏檢</span>
                      <strong>
                        {report.counts.missed}
                        <small> / {report.counts.defect}</small>
                      </strong>
                    </div>
                    <div>
                      <span>無法判定</span>
                      <strong>{report.counts.unknown}</strong>
                    </div>
                    <div>
                      <span>未標答案</span>
                      <strong>{report.counts.unlabeled}</strong>
                    </div>
                  </div>
                )}
                {job && (
                  <div className="panel result-detail">
                    <div className="section-row">
                      <h2>逐張檢查結果</h2>
                      <Choice
                        label="結果篩選"
                        value={filter}
                        onChange={setFilter}
                        options={[
                          { value: 'all', label: '全部結果' },
                          { value: 'false_positive', label: '只看正常品誤判' },
                          { value: 'missed', label: '只看瑕疵漏檢' },
                          { value: 'unknown', label: '無法判定' },
                        ]}
                      />
                    </div>
                    <div className="result-thumbs">
                      {filtered.map((r) => (
                        <StudioButton
                          key={r.image_id}
                          className={`result-thumb ${resultImage === r.image_id ? 'active' : ''}`}
                          onClick={() => setResultImage(r.image_id)}
                        >
                          <img
                            src={`/api/projects/${project.id}/images/${r.image_id}/file`}
                            alt={r.name}
                          />
                          <span className={`verdict ${r.decision}`}>
                            {r.decision}
                          </span>
                          <small>答案 {r.actual}</small>
                        </StudioButton>
                      ))}
                    </div>
                    {!filtered.length && <p>目前沒有符合篩選的圖片。</p>}
                    {result && (
                      <>
                        <div className="section-row">
                          <h3>{result.name}</h3>
                          <Choice
                            label="結果影像模式"
                            value={view}
                            onChange={setView}
                            options={[
                              {
                                value: 'overlay',
                                label: calibrationMode
                                  ? '差異疊圖＋區域'
                                  : '模型／流程輸出',
                              },
                              ...(job.method === 'dinov3' ||
                              job.method === 'pixel_compare'
                                ? [{ value: 'heat', label: '固定色階熱圖' }]
                                : []),
                              { value: 'crop', label: '檢查區裁切' },
                              { value: 'original', label: '原始影像' },
                            ]}
                          />
                        </div>
                        {result.error ? (
                          <div className="notice">無法判定：{result.error}</div>
                        ) : (
                          <>
                            <div className="comparison">
                              <figure>
                                <img
                                  src={`/api/projects/${project.id}/images/${job.snapshot.golden_id || result.image_id}/file`}
                                  alt="此次試跑使用的 Golden"
                                />
                                <figcaption>
                                  {job.snapshot.golden_id
                                    ? 'Golden · 本次工作參考品'
                                    : '原始輸入影像'}
                                </figcaption>
                              </figure>
                              <figure>
                                <img
                                  src={
                                    view === 'original'
                                      ? `/api/projects/${project.id}/images/${result.image_id}/file`
                                      : view === 'overlay'
                                        ? job.method === 'dinov3'
                                          ? `/api/jobs/${job.id}/preview/${result.image_id}?threshold=${threshold}&min_area=${area}`
                                          : result.overlay
                                        : result[view as 'crop' | 'heat']
                                  }
                                  alt="目前檢測結果"
                                />
                                <figcaption>
                                  {view === 'original'
                                    ? '原圖'
                                    : view === 'heat'
                                      ? '原始分數固定色階'
                                      : view === 'crop'
                                        ? '對齊後檢查 ROI'
                                        : calibrationMode
                                          ? '目前門檻下的檢查 ROI'
                                          : '專用判定輸出'}
                                </figcaption>
                              </figure>
                            </div>
                            <p>
                              {result.predicted_class && (
                                <>
                                  分類 {result.predicted_class} · 信心{' '}
                                  {((result.confidence || 0) * 100).toFixed(1)}%
                                  ·{' '}
                                </>
                              )}
                              {result.max_score !== undefined && (
                                <>最高差異 {result.max_score.toFixed(4)} · </>
                              )}
                              {result.anomaly_pixels !== undefined && (
                                <>異常面積 {result.anomaly_pixels} px · </>
                              )}
                              判定 {result.decision} · 原始試跑 {result.ms} ms
                            </p>
                            {result.detections && (
                              <p>
                                偵測 {result.detections.length} 個物件：
                                {result.detections
                                  .map(
                                    (d) =>
                                      `${d.name} ${(d.confidence * 100).toFixed(1)}%`,
                                  )
                                  .join('、') || '沒有符合篩選條件的物件'}
                              </p>
                            )}
                            <details>
                              <summary>查看每個步驟的執行紀錄</summary>
                              <Table>
                                <TableHeader>
                                  <TableRow>
                                    <TableHead>步驟</TableHead>
                                    <TableHead>輸出尺寸</TableHead>
                                    <TableHead>耗時</TableHead>
                                  </TableRow>
                                </TableHeader>
                                <TableBody>
                                  {result.traces?.map((t) => (
                                    <TableRow key={t.id}>
                                      <TableCell>{labels[t.kind]}</TableCell>
                                      <TableCell>
                                        {t.shape.join(' × ')}
                                      </TableCell>
                                      <TableCell>
                                        {t.ms} ms
                                        {t.match_score !== undefined
                                          ? ` · 定位 ${t.match_score.toFixed(3)}`
                                          : ''}
                                      </TableCell>
                                    </TableRow>
                                  ))}
                                </TableBody>
                              </Table>
                            </details>
                          </>
                        )}
                        <StudioButton
                          className="secondary"
                          onClick={() => {
                            setSelectedImage(result.image_id);
                            setTab('data');
                          }}
                        >
                          回資料工作區修正標記
                        </StudioButton>
                      </>
                    )}
                  </div>
                )}
                {!job && (
                  <div className="panel empty-state">
                    <SlidersHorizontal size={40} />
                    <h2>先執行一次批次試跑</h2>
                    <p>
                      DINOv3
                      試跑保存原始差異圖，供人工校準。分類與偵測則依專用節點規則產生判定。
                    </p>
                  </div>
                )}
              </section>
            </div>
          )}
          {tab === 'settings' && (
            <div className="settings-layout">
              <section className="panel">
                <h2>模型與執行環境</h2>
                {(['dinov3', 'classifier', 'detector'] as const).map((kind) => (
                  <div key={kind} className="panel">
                    <strong>{labels[kind]}</strong>
                    <p>
                      {health?.[kind]?.message || '未連線'}{' '}
                      {health?.[kind]?.model}
                    </p>
                    {health?.[kind]?.demo && (
                      <p className="notice">通用模型 · 非工件專用</p>
                    )}
                    <StudioButton
                      className="secondary"
                      disabled={busy || running}
                      onClick={() =>
                        action(async () => {
                          await api('/models/' + kind + '/verify', 'POST');
                          setHealth(await api('/health'));
                          notify('模型已完成實際推論驗證');
                        })
                      }
                    >
                      驗證並載入模型
                    </StudioButton>
                    {!!health?.[kind]?.classes?.length && (
                      <details>
                        <summary>
                          可辨識類別（{health[kind].classes!.length}）
                        </summary>
                        <p style={{ maxHeight: 200, overflow: 'auto' }}>
                          {health[kind].classes!.join('、')}
                        </p>
                      </details>
                    )}
                  </div>
                ))}
                <div className="status-item">
                  <strong>流程助手</strong>
                  <span>{health?.agent.message}</span>
                </div>

                <StudioButton
                  className="secondary"
                  onClick={() =>
                    action(async () => {
                      setHealth(await api('/health'));
                      notify('已更新環境狀態');
                    })
                  }
                >
                  <RefreshCw size={15} />
                  更新狀態
                </StudioButton>
              </section>
              <section className="panel">
                <h2>流程檔案</h2>
                <StudioButton
                  className="secondary"
                  onClick={() => {
                    const blob = new Blob([JSON.stringify(flow, null, 2)], {
                      type: 'application/json',
                    });
                    const url = URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = 'workflow.json';
                    a.click();
                    URL.revokeObjectURL(url);
                  }}
                >
                  <Download size={16} />
                  匯出流程 JSON
                </StudioButton>
                <input
                  ref={importRef}
                  hidden
                  type="file"
                  accept="application/json"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file)
                      void action(async () => {
                        if (file.size > 200000)
                          throw Error('流程檔上限 200 KB');
                        const f = JSON.parse(await file.text());
                        await api('/validate', 'POST', f);
                        updateFlow(f);
                        notify('流程已匯入草稿，請確認 Golden 與 ROI 後儲存');
                      });
                    e.target.value = '';
                  }}
                />
                <StudioButton
                  className="secondary"
                  onClick={() => importRef.current?.click()}
                >
                  匯入流程 JSON
                </StudioButton>
              </section>
            </div>
          )}
        </>
      )}
      <AlertDialog
        open={!!remove}
        onOpenChange={(open) => {
          if (!open) setRemove(null);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>移除這張圖片？</AlertDialogTitle>
            <AlertDialogDescription>
              將從目前資料集移除 {remove?.name}
              。本機原檔仍保留，現有校準將失效。
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>取消</AlertDialogCancel>
            <AlertDialogAction
              onClick={() => {
                if (remove && project)
                  void action(async () => {
                    await save();
                    await api(
                      '/projects/' + project.id + '/images/' + remove.id,
                      'DELETE',
                    );
                    const p = await refresh(project.id);
                    setSelectedImage(p.images[0]?.id || '');
                    setAnnotationDrafts((previous) => {
                      const next = { ...previous };
                      delete next[remove.id];
                      return next;
                    });
                    setRemove(null);
                    notify('圖片已從資料集移除，本機原檔仍保留');
                  });
              }}
            >
              移除圖片
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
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
