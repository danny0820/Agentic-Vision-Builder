'use client';
import '../instrumentation-client';
import ResizableWorkspace, {
  PanelResizeHandle,
} from '@/components/resizable-workspace';
import CollapsibleSection from '@/components/collapsible-section';
import { useEffect, useRef, useState, useCallback } from 'react';
import {
  ReactFlow,
  ReactFlowProvider,
  Background,
  Controls,
  MiniMap,
  NodeToolbar,
  Position,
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
  Download,
  Upload,
  ScanLine,
  Sparkles,
  AlertTriangle,
  RefreshCw,
  FolderOpen,
} from 'lucide-react';
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Slider } from '@/components/ui/slider';
import { Progress } from '@/components/ui/progress';
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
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
import NodeOperationDialog from '@/components/node-operation-dialog';
import AnnotationWorkspace from '@/components/annotation-workspace';
import NodeOutputPreview from '@/components/node-output-preview';
import { latestNodeOutputs } from '@/lib/node-preview-history';
import ThresholdTuner from '@/components/threshold-tuner';
import InspectionNode, {
  NodeExecutionContext,
} from '@/components/inspection-node';
import {
  api,
  decisionLabel,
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
type PreviewHistory = { projectId: string; jobs: Job[] };
function mergePreviewHistory(
  previous: PreviewHistory | null,
  projectId: string,
  jobs: Job[],
): PreviewHistory {
  const merged = new Map(
    (previous?.projectId === projectId ? previous.jobs : []).map((j) => [
      j.id,
      j,
    ]),
  );
  for (const job of jobs) {
    if (job.split === 'preview') merged.set(job.id, job);
  }
  return {
    projectId,
    jobs: [...merged.values()].sort((a, b) => a.created - b.created),
  };
}
function Studio() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [project, setProject] = useState<Project | null>(null);
  const [flow, setFlow] = useState<Flow>({ nodes: [], edges: [] });
  const [tab, setTab] = useState('flow');
  const [batchPanel, setBatchPanel] = useState<'test' | 'result' | null>(null);
  const [testUploadOpen, setTestUploadOpen] = useState(false);
  const [health, setHealth] = useState<{
    dinov3: ModelStatus;
    classifier: ModelStatus;
    detector: ModelStatus;
    agent: { mode: string; message: string };
  } | null>(null);
  const [busy, setBusy] = useState(true);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [dirty, setDirty] = useState(false);
  const [name, setName] = useState('');
  const [showCreate, setShowCreate] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [outputNodeId, setOutputNodeId] = useState<string | null>(null);
  const [previewHistory, setPreviewHistory] = useState<PreviewHistory | null>(
    null,
  );
  const [selectedImage, setSelectedImage] = useState('');
  const [annotationImage, setAnnotationImage] = useState('');
  const [savedGoldenId, setSavedGoldenId] = useState<string | null>(null);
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
  const [evaluation, setEvaluation] = useState<{
    key: string;
    report: Report | null;
    error?: string;
  } | null>(null);
  const [threshold, setThreshold] = useState(0.1);
  const [area, setArea] = useState(30);
  const evaluationKey = JSON.stringify([
    job?.id,
    job?.status,
    threshold,
    area,
    project?.revision,
  ]);
  const report = evaluation?.key === evaluationKey ? evaluation.report : null;
  const [filter, setFilter] = useState('all');
  const [resultImage, setResultImage] = useState('');
  const [view, setView] = useState('overlay');
  const [history, setHistory] = useState<Flow[]>([]);
  const uploadRef = useRef<HTMLInputElement>(null);
  const folderRef = useRef<HTMLInputElement>(null);
  const thresholdTestRef = useRef<HTMLInputElement>(null);
  const thresholdTestFolderRef = useRef<HTMLInputElement>(null);
  const executionLock = useRef(false);
  const [uploadProgress, setUploadProgress] = useState('');
  const importRef = useRef<HTMLInputElement>(null);
  const {
    screenToFlowPosition,
    fitView,
    zoomTo,
    getInternalNode,
    getZoom,
    setCenter,
  } = useReactFlow();
  const node = flow.nodes.find((n) => n.id === selected);
  const outputNode = flow.nodes.find((n) => n.id === outputNodeId);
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
  const currentPreviewSignature = project
    ? previewSignature(project, flow)
    : '';
  const previewImages =
    project && outputNode?.data.kind === 'reference'
      ? project.images.filter((image) => image.id === project.golden_id)
      : project?.images.filter((image) => image.id !== project.golden_id) || [];
  const previewEntries =
    project && outputNode?.data.kind === 'input'
      ? previewImages.map((image) => ({
          output: {
            image_id: image.id,
            url: image.url,
            kind: 'input' as const,
          },
          name: image.name,
          stale: false,
        }))
      : project && outputNode && previewHistory?.projectId === project.id
        ? latestNodeOutputs(
            previewHistory.jobs,
            outputNode.id,
            outputNode.data.kind,
            new Set(project.images.map((image) => image.id)),
            project.golden_id,
          ).map(({ output, job: j }) => ({
            output,
            name:
              project.images.find((i) => i.id === output.image_id)?.name ||
              j.results.find((r) => r.image_id === output.image_id)?.name ||
              output.image_id,
            stale:
              currentPreviewSignature !==
              previewSignature(j.snapshot, j.snapshot.workflow),
          }))
        : [];
  const updatePreviewJob = useCallback((projectId: string, next: Job) => {
    setPreviewJob(next);
    setPreviewHistory((previous) =>
      mergePreviewHistory(previous, projectId, [next]),
    );
  }, []);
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
    setPreviewHistory((previous) =>
      mergePreviewHistory(previous, p.id, p.jobs || []),
    );
    p = { ...p, jobs: (p.jobs || []).filter((j) => j.split !== 'preview') };
    setProject(p);
    setSavedGoldenId(p.golden_id);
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
  async function refreshDataset(pid: string) {
    const p = await api<Project>('/projects/' + pid);
    setSavedGoldenId(p.golden_id);
    // Dataset writes must not save or replace the workflow/configuration draft.
    setProject((current) =>
      current?.id === pid
        ? {
            ...current,
            images: p.images,
            golden_id: p.images.some((image) => image.id === current.golden_id)
              ? current.golden_id
              : null,
            revision: p.revision,
            calibration: p.calibration,
          }
        : current,
    );
    return p;
  }
  async function openProject(pid: string) {
    await action(async () => {
      const p = await refresh(pid);
      setSelectedImage(p.images[0]?.id || '');
      setAnnotationImage(p.images[0]?.id || '');
      setSelected(null);
      setOutputNodeId(null);
      setJob(p.jobs.find((j) => j.split !== 'preview') || null);
      setEvaluation(null);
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
    const controller = new AbortController();
    async function load() {
      try {
        const [h, ps] = await Promise.all([
          api<typeof health>('/health', 'GET', undefined, controller.signal),
          api<Project[]>('/projects', 'GET', undefined, controller.signal),
        ]);
        if (controller.signal.aborted) return;
        setHealth(h);
        setProjects(ps);
        if (ps.length) {
          const p = await api<Project>(
            '/projects/' + ps[0].id,
            'GET',
            undefined,
            controller.signal,
          );
          if (controller.signal.aborted) return;
          accept(p);
          setSelectedImage(p.images[0]?.id || '');
          setAnnotationImage(p.images[0]?.id || '');
          setJob(p.jobs.find((j) => j.split !== 'preview') || null);
        }
      } catch (e) {
        if (!controller.signal.aborted)
          setError(e instanceof Error ? e.message : String(e));
      } finally {
        if (!controller.signal.aborted) setBusy(false);
      }
    }
    void load();
    return () => controller.abort();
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
    setSavedGoldenId(merged.golden_id);
    setDirty(false);
    return merged;
  };
  const snapshot = useCallback(() => {
    setHistory((previous) => [...previous.slice(-19), structuredClone(flow)]);
  }, [flow]);
  const updateFlow = useCallback(
    (f: Flow) => {
      snapshot();
      setFlow(f);
      setDirty(true);
    },
    [snapshot],
  );
  function selectNode(id: string) {
    setSelected(id);
    setFlow((f) => ({
      ...f,
      nodes: f.nodes.map((n) => ({ ...n, selected: n.id === id })),
    }));
  }
  function openBatchPanel(kind: 'test' | 'result') {
    setError('');
    setMessage('');
    setBatchPanel(kind);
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
        await refreshDataset(project.id);
        if (ids.length) {
          if (tab === 'data') setAnnotationImage(ids[0]);
          else setSelectedImage(ids[0]);
        }
        notify(
          `已匯入 ${ids.length} 張圖片${files.length > images.length ? `，略過 ${files.length - images.length} 個非支援檔案` : ''}`,
        );
        if (failures.length) setError(failures.join('；'));
      } finally {
        setUploadProgress('');
      }
    });
  }
  async function uploadThresholdTests(files: File[]) {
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
        const saved = await save();
        const ids: string[] = [];
        const failures: string[] = [];
        for (const [index, file] of images.entries()) {
          setUploadProgress(
            `上傳測試圖片 ${index + 1} / ${images.length}：${file.name}`,
          );
          try {
            const form = new FormData();
            form.append('file', file);
            const added = await api<{ id: string }>(
              `/projects/${saved.id}/images?split=test`,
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
        if (!ids.length)
          throw new Error(failures.join('；') || '沒有成功上傳測試圖片');
        await refreshDataset(saved.id);
        const nextJob = await api<Job>(`/projects/${saved.id}/run`, 'POST', {
          split: 'test',
          image_ids: ids,
        });
        setJob(nextJob);
        setProject((current) =>
          current
            ? {
                ...current,
                jobs: [
                  nextJob,
                  ...current.jobs.filter((old) => old.id !== nextJob.id),
                ],
              }
            : current,
        );
        setThreshold(nextJob.snapshot.threshold);
        setArea(nextJob.snapshot.min_area);
        setEvaluation(null);
        setResultImage('');
        setFilter('all');
        setSelectedImage(ids[0]);
        setTestUploadOpen(false);
        setBatchPanel('test');
        notify(`已上傳 ${ids.length} 張新測試圖片，正使用目前門檻進行檢查。`);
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
      !project.images.length &&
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
          all_images: true,
        });
        updatePreviewJob(project.id, j);
        setOutputNodeId(target_id);
        notify(
          flow.nodes.find((n) => n.id === target_id)?.data.kind === 'reference'
            ? '正在準備正常參考 ROI，不執行待測路徑或模型。'
            : `正在對 ${j.total} 張圖片逐張執行上游至指定節點，輸出將逐步出現。`,
        );
      });
    } finally {
      executionLock.current = false;
    }
  }
  const previewJobId = previewJob?.id;
  const previewProjectId = project?.id;
  useEffect(() => {
    if (!previewJobId || !previewRunning || !previewProjectId) return;
    let disposed = false;
    const timer = setInterval(() => {
      void api<Job>('/jobs/' + previewJobId)
        .then((j) => {
          if (disposed) return;
          updatePreviewJob(previewProjectId, j);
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
  }, [previewJobId, previewRunning, previewProjectId, updatePreviewJob]);
  async function run(split = 'calibration') {
    if (hasAnnotationDrafts) {
      setError('請先保存標註草稿，再進行批次評估。');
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
      setEvaluation(null);
      notify('正在執行。每張圖片會保留判定或具體失敗原因。');
    });
  }
  const jobId = job?.id;
  const batchRunning = job?.status === 'queued' || job?.status === 'running';
  useEffect(() => {
    if (!jobId || !batchRunning) return;
    let disposed = false;
    const timer = setInterval(() => {
      void api<Job>('/jobs/' + jobId)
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
  }, [jobId, batchRunning]);
  useEffect(() => {
    if (!job || job.status !== 'completed') return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      void api<Report>(
        '/jobs/' + job.id + '/evaluate',
        'POST',
        { threshold, min_area: area },
        controller.signal,
      )
        .then((r) => {
          if (controller.signal.aborted) return;
          setEvaluation({ key: evaluationKey, report: r });
          setResultImage((current) =>
            r.results.some((i) => i.image_id === current)
              ? current
              : r.results[0]?.image_id || '',
          );
        })
        .catch((e) => {
          if (!controller.signal.aborted) {
            const message = e instanceof Error ? e.message : String(e);
            setEvaluation({ key: evaluationKey, report: null, error: message });
            setError(message);
          }
        });
    }, 200);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [job, threshold, area, evaluationKey]);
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
  }, [project, flow, dirty, updateFlow]);
  // A completed job's original verdicts do not reflect newly edited thresholds.
  const results =
    report?.results ??
    (job?.status === 'completed' ? [] : (job?.results ?? []));
  const evaluationMessage =
    job?.status === 'completed' && !report
      ? (evaluation?.key === evaluationKey && evaluation.error) ||
        '正在依目前設定重新計算結果…'
      : '';
  const result = results.find((r) => r.image_id === resultImage);
  const filtered = results.filter(
    (r) =>
      filter === 'all' ||
      (filter === 'normal' && r.decision === 'OK') ||
      (filter === 'anomaly' && r.decision === 'NG') ||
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
      <input
        hidden
        ref={thresholdTestRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        multiple
        onChange={(event) => {
          const files = Array.from(event.target.files || []);
          event.target.value = '';
          void uploadThresholdTests(files);
        }}
      />
      <input
        hidden
        ref={thresholdTestFolderRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        multiple
        {...{ webkitdirectory: '', directory: '' }}
        onChange={(event) => {
          const files = Array.from(event.target.files || []);
          event.target.value = '';
          void uploadThresholdTests(files);
        }}
      />
      <Dialog
        open={testUploadOpen}
        onOpenChange={(open) => {
          if (!busy && !running) setTestUploadOpen(open);
        }}
      >
        <DialogContent
          className="test-upload-dialog"
          showCloseButton={!busy && !running}
        >
          <div className="test-upload-heading">
            <span className="test-upload-heading-icon">
              <Upload size={22} aria-hidden="true" />
            </span>
            <div>
              <DialogTitle>上傳新測試圖片</DialogTitle>
              <DialogDescription>
                選擇圖片後，立即使用目前保存的門檻進行檢查。
              </DialogDescription>
            </div>
          </div>
          <div className="test-upload-lock-note">
            <span>測試設定已鎖定</span>
            <strong>threshold {project?.threshold.toFixed(4)}</strong>
            <strong>最小異常面積 {project?.min_area} px</strong>
          </div>
          {error && (
            <p role="alert" className="tuner-error">
              {error}
            </p>
          )}
          <div className="test-upload-actions">
            <StudioButton
              type="button"
              className="secondary test-upload-option"
              disabled={busy || running}
              onClick={() => {
                setError('');
                thresholdTestRef.current?.click();
              }}
            >
              <span className="test-upload-option-icon">
                <Images size={22} aria-hidden="true" />
              </span>
              <span className="test-upload-option-copy">
                <strong>選擇圖片</strong>
                <small>選擇單張或多張圖片</small>
              </span>
            </StudioButton>
            <StudioButton
              type="button"
              className="secondary test-upload-option"
              disabled={busy || running}
              onClick={() => {
                setError('');
                thresholdTestFolderRef.current?.click();
              }}
            >
              <span className="test-upload-option-icon">
                <FolderOpen size={22} aria-hidden="true" />
              </span>
              <span className="test-upload-option-copy">
                <strong>選擇資料夾</strong>
                <small>一次匯入資料夾內的圖片</small>
              </span>
            </StudioButton>
          </div>
          {uploadProgress ? (
            <output aria-live="polite" className="test-upload-progress">
              {uploadProgress}
            </output>
          ) : (
            <p className="test-upload-help">
              支援 PNG、JPEG、WebP，每張圖片上限 12
              MB。新圖片只用於測試，不會參與門檻調整。
            </p>
          )}
        </DialogContent>
      </Dialog>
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
        <div className="project-selector">
          {projects.length > 0 ? (
            <>
              <label htmlFor="active-project">專案</label>
              <Choice
                id="active-project"
                label="切換專案"
                value={project?.id || ''}
                disabled={busy || dirty || hasAnnotationDrafts}
                onChange={openProject}
                options={projects.map((p) => ({ value: p.id, label: p.name }))}
              />
            </>
          ) : (
            <h1>建立你的第一個檢測專案</h1>
          )}
        </div>
        <div className="toolbar">
          {dirty && <span className="unsaved">流程未儲存</span>}
          {hasAnnotationDrafts && (
            <StudioButton className="unsaved" onClick={() => setTab('data')}>
              標註草稿 {Object.keys(annotationDrafts).length} 張
            </StudioButton>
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
              className="primary save-action"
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
              setAnnotationImage('');
              setPlan(null);
              setEvaluation(null);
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
      {error && (
        <div className="feedback error" role="alert">
          <AlertTriangle size={17} />
          <span>{error}</span>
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
            data-tab={tab}
          >
            <TabsList variant="line">
              <TabsTrigger value="flow">
                <Workflow />
                流程建置
              </TabsTrigger>
              <TabsTrigger value="data">
                <Images />
                資料與標註 <span>{project.images.length}</span>
              </TabsTrigger>
              <TabsTrigger value="settings">
                <Settings2 />
                模型與設定
              </TabsTrigger>
              <span className="navigation-glider" aria-hidden="true" />
            </TabsList>
          </Tabs>
          {tab === 'flow' && (
            <ResizableWorkspace className="work-grid">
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
                <PanelResizeHandle side="left" label="節點工具" />
                <CollapsibleSection title={'節點工具'}>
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
                  {!project.images.length && (
                    <StudioButton
                      className="secondary full"
                      disabled={busy || running}
                      onClick={() =>
                        void action(async () => {
                          await save();
                          const p = await api<Project>(
                            '/projects/' + project.id + '/demo',
                            'POST',
                          );
                          accept(p);
                          setSelectedImage(p.golden_id || '');
                          setAnnotationImage(p.images[0]?.id || '');
                          notify('已載入合成練習資料，使用像素差異（非 AI）。');
                        })
                      }
                    >
                      載入合成練習流程
                    </StudioButton>
                  )}
                </CollapsibleSection>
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
                      shownNodeId: outputNodeId,
                      show: (id) => {
                        selectNode(id);
                        setOutputNodeId((current) =>
                          current === id ? null : id,
                        );
                        if (outputNodeId === id) return;
                        const target = getInternalNode(id);
                        if (target) {
                          const zoom = getZoom();
                          // Keep the node and its 248px preview (12px gap) in view.
                          void setCenter(
                            target.internals.positionAbsolute.x +
                              (target.measured.width || 240) / 2 +
                              130 / zoom,
                            target.internals.positionAbsolute.y +
                              (target.measured.height || 140) / 2,
                            { zoom, duration: 180 },
                          );
                        }
                      },
                      canRun: project.images.length > 0,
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
                      {outputNode && (
                        <NodeToolbar
                          nodeId={outputNode.id}
                          isVisible
                          position={Position.Right}
                          offset={12}
                          style={{ zIndex: 20 }}
                        >
                          <NodeOutputPreview
                            key={`${project.id}:${outputNode.id}`}
                            kind={outputNode.data.kind}
                            entries={previewEntries}
                            initialImageId={
                              outputNode.data.kind === 'input'
                                ? selectedImage
                                : undefined
                            }
                            running={
                              previewRunning &&
                              previewJob?.target_id === outputNode.id
                            }
                            onClose={() => setOutputNodeId(null)}
                          />
                        </NodeToolbar>
                      )}
                    </ReactFlow>
                  </NodeExecutionContext.Provider>
                </div>
              </section>
              <aside className="panel node-inspector" aria-label="節點設定">
                <PanelResizeHandle side="right" label="節點設定" />
                <CollapsibleSection title={'節點設定'}>
                  {previewRunning && (
                    <div className="node-run-status">
                      <output aria-live="polite">
                        節點執行中 · 已完成{' '}
                        {previewJob?.node_outputs?.length || 0} 個節點
                      </output>
                      <StudioButton
                        className="secondary full"
                        disabled={busy}
                        onClick={() =>
                          action(async () => {
                            if (!previewJob) return;
                            updatePreviewJob(
                              project.id,
                              await api<Job>(
                                '/jobs/' + previewJob.id + '/cancel',
                                'POST',
                              ),
                            );
                          })
                        }
                      >
                        取消節點試跑
                      </StudioButton>
                    </div>
                  )}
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
                      {node.data.kind === 'threshold' ? (
                        <>
                          <StudioButton
                            className="secondary full"
                            disabled={busy || running}
                            onClick={() => {
                              setError('');
                              setUploadProgress('');
                              setTestUploadOpen(true);
                            }}
                          >
                            <Upload size={16} />
                            上傳新測試圖片並檢查
                          </StudioButton>
                          <ThresholdTuner
                            key={project.id}
                            project={project}
                            disabled={busy || running || hasAnnotationDrafts}
                            prepare={save}
                            onSaved={accept}
                          />
                          <p className="muted">
                            使用已保存設定：threshold{' '}
                            {project.threshold.toFixed(4)} · 最小異常面積{' '}
                            {project.min_area}{' '}
                            px。新圖片只用於測試，不參與門檻調整。
                          </p>
                        </>
                      ) : node.data.kind === 'result' ? (
                        <StudioButton
                          className="primary full"
                          onClick={() => openBatchPanel('result')}
                        >
                          {job && ['queued', 'running'].includes(job.status)
                            ? '查看批次試跑進度'
                            : '批次試跑與檢查結果'}
                        </StudioButton>
                      ) : (
                        <NodeOperationDialog
                          key={node.id}
                          project={project}
                          node={node}
                          selectedImage={selectedImage}
                          disabled={busy || running}
                          uploadProgress={uploadProgress}
                          onUpload={() => uploadRef.current?.click()}
                          onFolder={() => folderRef.current?.click()}
                          onRemove={setRemove}
                          onModelSettings={() => setTab('settings')}
                          modelMessage={
                            node.data.kind === 'dinov3'
                              ? health?.dinov3.message
                              : node.data.kind === 'detector' ||
                                  node.data.kind === 'classifier'
                                ? health?.[node.data.kind].message
                                : undefined
                          }
                          onApply={async ({
                            project: changes,
                            data,
                            selectedImage: nextImage,
                          }) => {
                            setBusy(true);
                            try {
                              const saved = await api<Project>(
                                '/projects/' + project.id,
                                'PUT',
                                {
                                  ...project,
                                  ...changes,
                                  workflow: {
                                    ...flow,
                                    nodes: flow.nodes.map((n) =>
                                      n.id === node.id ? { ...n, data } : n,
                                    ),
                                  },
                                },
                              );
                              accept({ ...project, ...saved });
                              setSelectedImage(nextImage);
                              notify(`${labels[node.data.kind]}設定已保存`);
                            } finally {
                              setBusy(false);
                            }
                          }}
                        />
                      )}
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
                    <label htmlFor="inspection-method">
                      檢測方案
                      <Choice
                        id="inspection-method"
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
                </CollapsibleSection>
              </aside>
            </ResizableWorkspace>
          )}
          {tab === 'data' && (
            <AnnotationWorkspace
              key={project.id}
              project={{ ...project, golden_id: savedGoldenId }}
              selectedId={annotationImage}
              onSelect={setAnnotationImage}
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
                  await api(
                    '/projects/' + project.id + '/images/' + id,
                    'PUT',
                    ann,
                  );
                  await refreshDataset(project.id);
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
              onRemove={setRemove}
              onUpload={() => uploadRef.current?.click()}
              onFolder={() => folderRef.current?.click()}
              busy={busy || running}
              uploadProgress={uploadProgress}
            />
          )}
          <Dialog
            open={batchPanel !== null && tab === 'flow'}
            onOpenChange={(open) => {
              if (!open) setBatchPanel(null);
            }}
          >
            <DialogContent className="batch-node-dialog">
              <DialogTitle>
                {batchPanel === 'test'
                  ? 'DINOv3 異常門檻 · 新圖片測試'
                  : '結果顯示節點 · 批次試跑與結果'}
              </DialogTitle>
              <DialogDescription>
                {batchPanel === 'test'
                  ? '使用已保存的門檻檢查這次新上傳的圖片；測試資料不會用來調整門檻。'
                  : '在流程內完成批次試跑、校準與結果檢查。關閉視窗後工作會繼續執行，可從節點再次開啟。'}
              </DialogDescription>
              {error && (
                <p role="alert" className="notice">
                  {error}
                </p>
              )}
              {!error && message && (
                <output className="notice" aria-live="polite">
                  {message}
                </output>
              )}
              <ResizableWorkspace className="results-layout">
                <aside className="panel calibration">
                  <PanelResizeHandle
                    side="left"
                    label={batchPanel === 'test' ? '測試設定' : '門檻校準'}
                  />
                  <CollapsibleSection
                    title={
                      batchPanel === 'test'
                        ? '目前門檻測試'
                        : calibrationMode
                          ? '門檻校準'
                          : '流程試跑與結果'
                    }
                  >
                    <p>
                      {batchPanel === 'test'
                        ? '本次圖片只用來確認目前判定是否符合預期，不會重新校準或改動門檻。未提供人工答案時，請逐張查看正常／異常結果。'
                        : calibrationMode
                          ? '門檻越低越敏感。請同時檢查誤判與漏檢，再保存設定。'
                          : '此流程不使用 DINOv3 異常门檻。分類與偵測請在專用節點設定類別、信心及判定規則。'}
                      {dirty ? ' 專案有未儲存變更，請先儲存並重新試跑。' : ''}
                    </p>
                    {batchPanel === 'test' && (
                      <dl className="test-threshold-summary">
                        <div>
                          <dt>Threshold</dt>
                          <dd>{threshold.toFixed(4)}</dd>
                        </div>
                        <div>
                          <dt>最小異常面積</dt>
                          <dd>{area} px</dd>
                        </div>
                      </dl>
                    )}
                    {batchPanel !== 'test' && (
                      <div className="toolbar vertical">
                        <StudioButton
                          className="primary"
                          disabled={
                            busy ||
                            running ||
                            hasAnnotationDrafts ||
                            !project.images.some(
                              (i) => i.annotation.split === 'calibration',
                            )
                          }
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
                            hasAnnotationDrafts ||
                            !project.images.some(
                              (i) => i.annotation.split === 'test',
                            ) ||
                            (flowMethod === 'dinov3' && !project.calibration)
                          }
                          onClick={() => run('test')}
                        >
                          評估獨立測試集
                        </StudioButton>
                      </div>
                    )}
                    {batchPanel !== 'test' && project.jobs.length > 0 && (
                      <label htmlFor="job-history">
                        歷史工作
                        <Choice
                          id="job-history"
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
                                        ...p.jobs.filter(
                                          (old) => old.id !== j.id,
                                        ),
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
                        {batchPanel === 'test'
                          ? '新上傳圖片測試，門檻鎖定'
                          : job.split === 'test'
                            ? '獨立測試，門檻鎖定'
                            : job.split === 'tuning'
                              ? '手動挑選的門檻調整樣本，非獨立測試'
                              : calibrationMode
                                ? '校準資料，可調異常門檻'
                                : '驗證資料，使用節點判定規則'}
                      </p>
                    )}
                    {calibrationMode && batchPanel !== 'test' && (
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
                                Math.min(
                                  1,
                                  Math.max(0, Number(e.target.value)),
                                ),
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
                          className="primary save-action full"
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
                  </CollapsibleSection>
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
                  {evaluationMessage && (
                    <p aria-live="polite">{evaluationMessage}</p>
                  )}
                  {report && (
                    <div className="metrics">
                      {batchPanel === 'test' ? (
                        <>
                          <div>
                            <span>本次測試</span>
                            <strong>{results.length}</strong>
                          </div>
                          <div>
                            <span>判定正常</span>
                            <strong>
                              {
                                results.filter((r) => r.decision === 'OK')
                                  .length
                              }
                            </strong>
                          </div>
                          <div>
                            <span>判定異常</span>
                            <strong>
                              {
                                results.filter((r) => r.decision === 'NG')
                                  .length
                              }
                            </strong>
                          </div>
                          <div>
                            <span>無法判定</span>
                            <strong>
                              {
                                results.filter((r) => r.decision === 'UNKNOWN')
                                  .length
                              }
                            </strong>
                          </div>
                        </>
                      ) : (
                        <>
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
                        </>
                      )}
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
                          options={
                            batchPanel === 'test'
                              ? [
                                  { value: 'all', label: '全部結果' },
                                  { value: 'normal', label: '只看正常' },
                                  { value: 'anomaly', label: '只看異常' },
                                  { value: 'unknown', label: '無法判定' },
                                ]
                              : [
                                  { value: 'all', label: '全部結果' },
                                  {
                                    value: 'false_positive',
                                    label: '只看正常品誤判',
                                  },
                                  {
                                    value: 'missed',
                                    label: '只看瑕疵漏檢',
                                  },
                                  { value: 'unknown', label: '無法判定' },
                                ]
                          }
                        />
                      </div>
                      <CollapsibleSection title={'檢查圖片'}>
                        <div className="result-thumbs">
                          {filtered.map((r) => (
                            <StudioButton
                              key={r.image_id}
                              className={`result-thumb ${resultImage === r.image_id ? 'active' : ''}`}
                              onClick={() => setResultImage(r.image_id)}
                            >
                              {/* eslint-disable-next-line next/no-img-element -- Local inspection results preserve original image pixels. */}
                              <img
                                src={`/api/projects/${project.id}/images/${r.image_id}/file`}
                                alt={r.name}
                              />
                              <span className={`verdict ${r.decision}`}>
                                {decisionLabel(r.decision)}
                              </span>
                              <small>
                                {batchPanel === 'test'
                                  ? '待人工確認'
                                  : `答案 ${r.actual}`}
                              </small>
                            </StudioButton>
                          ))}
                        </div>
                      </CollapsibleSection>
                      {!filtered.length && !evaluationMessage && (
                        <p>目前沒有符合篩選的圖片。</p>
                      )}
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
                            <div className="notice">
                              無法判定：{result.error}
                            </div>
                          ) : (
                            <>
                              <div className="comparison result-comparison">
                                <figure>
                                  {/* eslint-disable-next-line next/no-img-element -- Local inspection results preserve original image pixels. */}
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
                                  {(result.decision === 'OK' ||
                                    result.decision === 'NG') && (
                                    <output
                                      className={`result-image-status ${result.decision}`}
                                      aria-label={`檢測結果：${decisionLabel(result.decision)}`}
                                    >
                                      {decisionLabel(result.decision)}
                                    </output>
                                  )}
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
                                    {((result.confidence || 0) * 100).toFixed(
                                      1,
                                    )}
                                    % ·{' '}
                                  </>
                                )}
                                {result.max_score !== undefined && (
                                  <>最高差異 {result.max_score.toFixed(4)} · </>
                                )}
                                {result.anomaly_pixels !== undefined && (
                                  <>異常面積 {result.anomaly_pixels} px · </>
                                )}
                                判定 {decisionLabel(result.decision)} · 原始試跑{' '}
                                {result.ms} ms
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
              </ResizableWorkspace>
            </DialogContent>
          </Dialog>
          {tab === 'settings' && (
            <ResizableWorkspace className="settings-layout">
              <section className="panel resizable-side">
                <PanelResizeHandle side="left" label="模型與執行環境" />
                <CollapsibleSection title={'模型與執行環境'}>
                  {(['dinov3', 'classifier', 'detector'] as const).map(
                    (kind) => (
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
                    ),
                  )}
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
                </CollapsibleSection>
              </section>
              <section className="panel">
                <CollapsibleSection title={'流程檔案'}>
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
                </CollapsibleSection>
              </section>
            </ResizableWorkspace>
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
              {remove?.id === savedGoldenId &&
                '這張圖是目前的 Golden，移除時會解除正常參考設定，之後需重新選擇參考圖。'}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>取消</AlertDialogCancel>
            <AlertDialogAction
              onClick={() => {
                if (remove && project)
                  void action(async () => {
                    await api(
                      '/projects/' + project.id + '/images/' + remove.id,
                      'DELETE',
                    );
                    const p = await refreshDataset(project.id);
                    setAnnotationImage(p.images[0]?.id || '');
                    if (selectedImage === remove.id) setSelectedImage('');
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
