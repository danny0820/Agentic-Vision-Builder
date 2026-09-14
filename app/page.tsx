'use client';
/* eslint-disable next/no-img-element -- Local dataset and inference images retain original pixels. */
import '../instrumentation-client';
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ReactFlow,
  ReactFlowProvider,
  Background,
  Controls,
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
  Play,
  Save,
  Plus,
  Undo2,
  ScanLine,
  Trash2,
  LockKeyhole,
  ArrowRight,
  XCircle,
  X,
  Sparkles,
  Tags,
} from 'lucide-react';
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs';
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import JobActivity from '@/components/job-activity';
import StudioButton from '@/components/studio-button';
import WorkflowPresets from '@/components/workflow-presets';
import { applyWorkflowPreset } from '@/lib/workflow-presets';
import { restoreTrainingProcessing } from '@/lib/training-workflow';
import { inferenceSelection } from '@/lib/inference-selection';
import {
  nodeCollections,
  nodeImages,
  registerNodeUpload,
} from '@/lib/node-images';
import {
  availableNodeGroups,
  insertWorkflowNode,
  removeWorkflowNode,
  nodeInsertionIssue,
} from '@/lib/node-library';
import NodeIcon from '@/components/node-icon';
import NodeHelp, { NodeDescription } from '@/components/node-help';
import { Choice } from '@/components/inspection-controls';
import NodeOperationDialog from '@/components/node-operation-dialog';
import InspectionVersionManager from '@/components/inspection-version-manager';
import LabelWorkbench from '@/components/label-workbench';
import AgentWorkbench from '@/components/agent-workbench';
import type { AgentPlan } from '@/lib/agent';
import FlowImagePicker from '@/components/flow-image-picker';
import NodeOutputPreview from '@/components/node-output-preview';
import NodeOutputAnchor from '@/components/node-output-anchor';
import InspectionNode, {
  NodeExecutionContext,
} from '@/components/inspection-node';
import TrainingPanel, {
  type TrainingPanelHandle,
} from '@/components/training-panel';
import {
  trainingNodeAction,
  refreshWorkspaceImages,
} from '@/lib/training-flow';
import InspectionReport from '@/components/inspection-report';
import ResizableWorkspace, {
  PanelResizeHandle,
} from '@/components/resizable-workspace';
import { latestNodeOutputs } from '@/lib/node-preview-history';
import {
  api,
  labels,
  decisionLabel,
  defaultTraining,
  emptyImageSets,
  methods,
  type Project,
  type Method,
  type WorkspaceMode,
  type Workspace,
  type Flow,
  type Kind,
  type InspectNode,
  type Asset,
  type Job,
  type TrainingArtifact,
  type InspectionVersion,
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
    image_sets: { ...emptyImageSets(), ...p.image_sets },
    image_collections: nodeCollections(p),
  };
}
function normalize(p: Project): Project {
  return {
    ...p,
    method: p.method || 'patchcore',
    mode: p.mode || 'train',
    training: { ...defaultTraining, ...p.training },
    image_sets: { ...emptyImageSets(), ...p.image_sets },
    image_collections: nodeCollections({
      ...p,
      image_sets: { ...emptyImageSets(), ...p.image_sets },
    }),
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
  const [labelVisited, setLabelVisited] = useState(false);
  const [agentVisited, setAgentVisited] = useState(false);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState('');
  const [message, setMessage] = useState('');
  const [dirty, setDirty] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [shown, setShown] = useState<string | null>(null);
  const [selectedImage, setSelectedImage] = useState('');
  const [job, setJob] = useState<Job | null>(null);
  const [artifacts, setArtifacts] = useState<TrainingArtifact[]>([]);
  const [versions, setVersions] = useState<InspectionVersion[]>([]);
  const [trainingArtifact, setTrainingArtifact] = useState<{
    key: string;
    id: string;
  } | null>(null);
  const [history, setHistory] = useState<Record<string, Flow[]>>({});
  const [viewports, setViewports] = useState<Record<string, Viewport>>({});
  const [createOpen, setCreateOpen] = useState(false);
  const [deleteProjectOpen, setDeleteProjectOpen] = useState(false);
  const [deleteProjectError, setDeleteProjectError] = useState('');
  const [newName, setNewName] = useState('');
  const [remove, setRemove] = useState<Asset[] | null>(null);
  const [uploadProgress, setUploadProgress] = useState('');
  const [resultImage, setResultImage] = useState('');
  const [resultFilter, setResultFilter] = useState('all');
  const [resultView, setResultView] = useState('overlay');
  const [resultsOpen, setResultsOpen] = useState(false);
  const uploadRef = useRef<HTMLInputElement>(null);
  const folderRef = useRef<HTMLInputElement>(null);
  const calibrationUploadRef = useRef<HTMLInputElement>(null);
  const calibrationFolderRef = useRef<HTMLInputElement>(null);
  const actionLock = useRef(false);
  const trainingPanelRef = useRef<TrainingPanelHandle>(null);
  const { fitView } = useReactFlow();
  const running = active(job),
    locked = busy || running,
    isTrain = project?.mode === 'train',
    editable = isTrain && !locked;
  const workspaceKey = project
    ? `${project.id}:${project.method}:${project.mode}`
    : '';
  const selectTrainingArtifact = useCallback(
    (id: string) => {
      setTrainingArtifact({ key: workspaceKey, id });
    },
    [workspaceKey],
  );
  const node = flow.nodes.find((n) => n.id === selected),
    outputNode = flow.nodes.find((n) => n.id === shown && n.id === selected);
  const version = versions.find(
    (v) => v.id === project?.active_versions[project.method],
  );
  const inferenceSources = [
    ...(artifacts.find((artifact) => artifact.id === version?.artifact_id)
      ?.sources || []),
    ...(version?.calibration_sources || []),
  ];
  const inference = inferenceSelection(
    project ? nodeImages(project, 'test') : [],
    inferenceSources,
    selectedImage,
    project?.image_sets.test || [],
    project?.golden_id,
  );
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
            ...refreshWorkspaceImages(
              p,
              remote.images.map((i) => i.id),
            ),
            images: remote.images,
            workspaces: Object.fromEntries(
              Object.entries(p.workspaces).map(([key, ws]) => [
                key,
                refreshWorkspaceImages(
                  ws,
                  remote.images.map((i) => i.id),
                ),
              ]),
            ),
            revision: remote.revision,
            calibration: remote.calibration,
            jobs: remote.jobs,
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
  async function applyAgentPlan(
    plan: AgentPlan,
    target: 'new' | 'current',
    name: string,
  ) {
    if (actionLock.current || busy) throw Error('請等待目前操作完成');
    if (target === 'current' && (!project || running))
      throw Error('請先選擇專案，並等待目前工作完成');
    actionLock.current = true;
    setBusy(true);
    try {
      const current = project && dirty ? await save() : project;
      const next = normalize(
        await api<Project>(
          `/agent/plans/${plan.id}/apply`,
          'POST',
          target === 'current' && current
            ? { project_id: current.id, expected_revision: current.revision }
            : { name: name.trim() || plan.project_name },
        ),
      );
      accept(next);
      projectRef.current = next;
      setProjects((items) => [
        next,
        ...items.filter((item) => item.id !== next.id),
      ]);
      setSelected(null);
      setShown(null);
      setSelectedImage(next.images[0]?.id || '');
      setJob(null);
      setTrainingArtifact(null);
      setResultsOpen(false);
      setArtifacts([]);
      setVersions([]);
      const replaced = new Set([
        `${next.id}:${plan.method}:train`,
        `${next.id}:${plan.method}:inference`,
      ]);
      setHistory((items) =>
        Object.fromEntries(
          Object.entries(items).filter(([key]) => !replaced.has(key)),
        ),
      );
      setViewports((items) =>
        Object.fromEntries(
          Object.entries(items).filter(([key]) => !replaced.has(key)),
        ),
      );
      setError('');
      setMessage('Agent 已建立訓練與檢測流程，請從訓練資料節點開始。');
      setTab('flow');
      void refreshResources(next.id).catch((reason: unknown) =>
        setError(reason instanceof Error ? reason.message : String(reason)),
      );
      setTimeout(() => void fitView({ padding: 0.2, maxZoom: 1 }), 50);
    } finally {
      actionLock.current = false;
      setBusy(false);
    }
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
    await refreshResources(pid);
  }
  async function deleteCurrentProject() {
    if (!project) return;
    await api(`/projects/${project.id}`, 'DELETE');
    setDeleteProjectOpen(false);
    setDirty(false);
    setProject(null);
    projectRef.current = null;
    setFlow({ nodes: [], edges: [] });
    setJob(null);
    setSelected(null);
    setShown(null);
    setSelectedImage('');
    setArtifacts([]);
    setVersions([]);
    setResultsOpen(false);
    setTrainingArtifact(null);
    const remaining = await api<Project[]>('/projects');
    setProjects(remaining);
    if (remaining.length) {
      const next = normalize(
        await api<Project>(`/projects/${remaining[0].id}`),
      );
      accept(next);
      projectRef.current = next;
      setSelectedImage(next.images[0]?.id || '');
      setJob(next.jobs.find((item) => active(item)) || next.jobs[0] || null);
      await refreshResources(next.id);
    }
    setMessage('已刪除專案。');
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
    if (!dirty) return;
    const listener = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener('beforeunload', listener);
    return () => window.removeEventListener('beforeunload', listener);
  }, [dirty]);
  const jobId = job?.id;
  useEffect(() => {
    if (!jobId || !running) return;
    let disposed = false;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = () => {
      void api<Job>(`/jobs/${jobId}`, 'GET', undefined, controller.signal)
        .then(async (next) => {
          if (disposed) return;
          rememberJob(next);
          if (next.error) setError(next.error);
          if (!active(next)) await refreshResources();
          else if (!disposed) timer = setTimeout(poll, 800);
        })
        .catch((e) => {
          if (!disposed) {
            setError(String(e));
            timer = setTimeout(poll, 1500);
          }
        });
    };
    timer = setTimeout(poll, 300);
    return () => {
      disposed = true;
      controller.abort();
      clearTimeout(timer);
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
    else if (
      changes.some(
        (c) => c.type === 'select' && c.id === selected && !c.selected,
      )
    ) {
      setSelected(null);
      setShown(null);
    }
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
  async function loadPreset(method: Method) {
    if (!project) return;
    const template = await api<Flow>(`/templates/${method}?mode=train`);
    const saved = await save();
    const next = applyWorkflowPreset(saved, template, method, defaultTraining);
    const key = `${project.id}:${method}:train`;
    await persist(next.project, next.project.workflow);
    if (next.previousFlow) {
      setHistory((previous) => ({
        ...previous,
        [key]: [...(previous[key] || []).slice(-19), next.previousFlow!],
      }));
    }
    setSelected(null);
    setShown(null);
    setJob(
      saved.jobs.find(
        (item) =>
          item.method === method &&
          ['training', 'calibration'].includes(item.kind || ''),
      ) || null,
    );
    setMessage('已載入預建流程');
    setTimeout(() => void fitView({ padding: 0.2, maxZoom: 1 }), 50);
  }
  function chooseLibraryNode(kind: Kind) {
    const existing = flow.nodes.find((item) => item.data.kind === kind);
    if (existing) {
      setSelected(existing.id);
      setShown(null);
      return;
    }
    if (
      !project ||
      !editable ||
      nodeInsertionIssue(kind, project.method, project.mode, flow)
    )
      return;
    const id = crypto.randomUUID();
    changeFlow(insertWorkflowNode(flow, kind, id, selected));
    setSelected(id);
    setShown(null);
  }
  async function runUntil(id: string) {
    if (!project) return;
    const target = flow.nodes.find((n) => n.id === id);
    setSelected(id);
    if (!target) return;
    const trainingAction = isTrain
      ? trainingNodeAction(target.data.kind)
      : null;
    if (trainingAction) {
      trainingPanelRef.current?.run(trainingAction);
      return;
    }
    await action(async () => {
      const inferencePreview =
        !isTrain && target.data.kind !== 'reference' && version?.valid;
      if (inferencePreview && !inference.images.length)
        throw Error('請選取未用於訓練或校準的檢測圖片');
      const saved = await save();
      rememberJob(
        await api<Job>(`/projects/${saved.id}/run`, 'POST', {
          target_id: id,
          ...(isTrain && target.data.kind !== 'reference'
            ? { split: 'train' }
            : inferencePreview
              ? { image_ids: inference.images.map((image) => image.id) }
              : { all_images: true }),
          version_id: saved.active_versions[saved.method],
        }),
      );
      setShown(id);
    });
  }
  async function runInference(split?: 'test') {
    if (!project) return;
    await action(async () => {
      if (!version?.valid) throw Error('請先選用有效的檢測版本');
      const imageIds = split
        ? inference.imageIds
        : inference.imageId
          ? [inference.imageId]
          : [];
      if (!imageIds.length) throw Error('請選取未用於訓練或校準的檢測圖片');
      const saved = await persist({
        ...project,
        image_sets: { ...project.image_sets, test: inference.imageIds },
      });
      rememberJob(
        await api<Job>(`/projects/${saved.id}/run`, 'POST', {
          version_id: version.id,
          image_ids: imageIds,
          ...(split ? { split } : {}),
        }),
      );
      setResultsOpen(true);
    });
  }
  async function upload(
    files: File[],
    purpose: 'train' | 'calibration' | 'test' = isTrain ? 'train' : 'test',
  ) {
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
                  `/projects/${project.id}/images`,
                  'POST',
                  form,
                )
              ).id,
            );
          } catch (e) {
            failures.push(`${file.name}：${String(e)}`);
          }
        }
        const remote = await refreshDataset(project.id);
        if (ids.length) {
          await persist({
            ...project,
            images: remote.images,
            revision: remote.revision,
            ...registerNodeUpload(project, ids, purpose),
          });
        }
        if (ids.length) setSelectedImage(ids[0]);
        setMessage(
          `已匯入 ${ids.length} 張${purpose === 'calibration' ? '校準' : purpose === 'test' ? '檢測' : '訓練'}圖片。`,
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
  const resourceArtifact = isTrain
    ? running && job?.kind === 'training' && job.method === project?.method
      ? undefined
      : trainingArtifact?.key === workspaceKey
        ? methodArtifacts.find((a) => a.id === trainingArtifact.id)
        : job?.method === project?.method &&
            (job.kind === 'training' || job.kind === 'calibration')
          ? methodArtifacts.find((a) => a.id === job.artifact_id)
          : methodArtifacts[0]
    : methodArtifacts.find((a) => a.id === version?.artifact_id);
  const validationJob = methodJobs.find(
    (j) => j.kind === 'calibration' && j.artifact_id === resourceArtifact?.id,
  );
  const recordedOutputs =
    project && outputNode
      ? latestNodeOutputs(
          project.jobs.filter(
            (j) =>
              j.method === project.method &&
              (!j.snapshot?.mode || j.snapshot.mode === project.mode),
          ),
          outputNode.id,
          outputNode.data.kind,
          new Set([
            ...(isTrain
              ? project.images.filter((image) =>
                  project.image_sets.train.includes(image.id),
                )
              : inference.images
            ).map((image) => image.id),
            ...(isTrain &&
            job?.kind === 'training' &&
            job.method === project.method
              ? job.sources?.map((source) => source.id) || []
              : []),
          ]),
          project.golden_id,
        ).map(({ output, job: j }) => ({
          output,
          previousRun: !!job && job.id !== j.id,
          name:
            project.images.find((i) => i.id === output.image_id)?.name ||
            j.sources?.find((source) => source.id === output.image_id)?.name ||
            output.image_id,
          stale:
            j.version_id && project.mode === 'inference'
              ? j.version_id !== version?.id
              : !j.snapshot ||
                signature(project, flow) !==
                  signature(j.snapshot, j.snapshot.workflow),
        }))
      : [];
  const outputEntries = recordedOutputs.length
    ? recordedOutputs
    : project &&
        outputNode &&
        ['input', 'train_input'].includes(outputNode.data.kind)
      ? (outputNode.data.kind === 'input' && !isTrain
          ? inference.images
          : project.images.filter((image) =>
              outputNode.data.kind === 'input'
                ? image.id !== project.golden_id
                : project.image_sets.train.includes(image.id),
            )
        ).map((i) => ({
          output: { image_id: i.id, url: i.url, kind: outputNode.data.kind },
          name: i.name,
          stale: false,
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
  return (
    <main className="studio">
      <header className="topbar">
        <div className="brand">
          <ScanLine />
          Agentic Vision Builder
        </div>
        <div className="top-status">
          <i className={health ? 'online' : ''} />
          {health ? '已連線' : '尚未連線'}
        </div>
      </header>
      <div
        className="workspace-title"
        style={tab === 'label' ? { display: 'none' } : undefined}
      >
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
          <StudioButton
            className="danger-quiet"
            disabled={locked || !project}
            onClick={() => {
              setDeleteProjectError('');
              setDeleteProjectOpen(true);
            }}
          >
            <Trash2 size={16} />
            刪除專案
          </StudioButton>
        </div>
        <div className="toolbar">
          <span className="muted">{dirty ? '尚未儲存' : '已儲存'}</span>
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
      <div
        className="lifecycle-feedback"
        aria-live="polite"
        style={tab === 'label' ? { display: 'none' } : undefined}
      >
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
      <input
        hidden
        type="file"
        ref={calibrationUploadRef}
        multiple
        accept="image/png,image/jpeg,image/webp"
        onChange={(e) => {
          void upload(Array.from(e.target.files || []), 'calibration');
          e.target.value = '';
        }}
      />
      <input
        hidden
        type="file"
        ref={calibrationFolderRef}
        multiple
        {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
        onChange={(e) => {
          void upload(Array.from(e.target.files || []), 'calibration');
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
      <Tabs
        value={tab}
        onValueChange={(value) => {
          setTab(value);
          if (value === 'label') setLabelVisited(true);
          if (value === 'agent') setAgentVisited(true);
        }}
        className="lifecycle-navigation"
      >
        <TabsList aria-label="主要工作區">
          <TabsTrigger value="flow">
            <Workflow size={16} />
            流程建置
          </TabsTrigger>
          <TabsTrigger value="label">
            <Tags size={16} />
            Label
          </TabsTrigger>
          <TabsTrigger value="agent">
            <Sparkles size={16} />
            Agent
          </TabsTrigger>
        </TabsList>
      </Tabs>
      {labelVisited && (
        <div hidden={tab !== 'label'}>
          <LabelWorkbench />
        </div>
      )}
      {agentVisited && (
        <div hidden={tab !== 'agent'}>
          <AgentWorkbench
            project={project}
            disabled={locked}
            onApply={applyAgentPlan}
          />
        </div>
      )}
      {tab === 'label' || tab === 'agent' ? null : !project ? (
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
          {tab === 'flow' && (
            <>
              <div className="flow-controls">
                <div className="lifecycle-methods">
                  <WorkflowPresets
                    selected={project.method}
                    disabled={locked}
                    onSelect={(method) => void action(() => loadPreset(method))}
                  />
                </div>
                <section className="mode-bar" aria-label="流程模式">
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
                        訓練
                      </TabsTrigger>
                      <TabsTrigger value="inference" disabled={locked}>
                        檢測
                      </TabsTrigger>
                    </TabsList>
                  </Tabs>
                </section>
              </div>
              {!isTrain && (
                <div className="inference-version-control">
                  <label htmlFor="inference-version">
                    檢測版本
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
                  {!version?.valid && (
                    <p className="notice">
                      {version?.reason ||
                        (methodVersions.some((item) => item.valid)
                          ? '請在上方選用檢測版本。'
                          : '請先完成訓練並保存檢測版本。')}
                    </p>
                  )}
                  <StudioButton
                    className="secondary"
                    disabled={locked}
                    onClick={() =>
                      void action(async () => {
                        const saved = await save(),
                          recipe = version?.recipe;
                        if (recipe) {
                          const template = await api<Flow>(
                            `/templates/${project.method}?mode=train${recipe.workflow.nodes.some((n) => n.data.kind === 'align') ? '&align=true' : ''}`,
                          );
                          const trainingFlow = restoreTrainingProcessing(
                            template,
                            recipe.workflow,
                          );
                          const sourceWorkspace = {
                            ...workspaceOf(recipe),
                            workflow: trainingFlow,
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
                            trainingFlow,
                          );
                        } else await switchWorkspace(project.method, 'train');
                        setSelected(null);
                        setShown(null);
                        setMessage('已建立 Train 草稿，既有檢測版本保留不變。');
                      })
                    }
                  >
                    <ArrowRight size={15} />
                    {version ? '編輯此版本' : '前往訓練'}
                  </StudioButton>
                  <InspectionVersionManager
                    key={workspaceKey}
                    versions={methodVersions}
                    activeId={version?.id}
                    disabled={locked}
                    onDelete={async (id) => {
                      const next = await api<Project>(
                        `/projects/${project.id}/versions/${id}`,
                        'DELETE',
                      );
                      accept({ ...project, ...next });
                      setVersions((items) =>
                        items.filter((item) => item.id !== id),
                      );
                      setSelected(null);
                      setShown(null);
                      setMessage('已刪除檢測版本，歷史結果保留。');
                    }}
                  />
                </div>
              )}
              {project.migration_required && (
                <p className="notice lifecycle-feedback">
                  舊異常流程已轉為 PatchCore
                  訓練草稿。請重新建庫與校準，歷史結果仍保留。
                </p>
              )}
              {job && (running || job.error) && (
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
                            : '檢測工作'}
                      </strong>
                      <p className="muted">
                        工作 {job.id.slice(0, 8)}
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
                  <JobActivity job={job} />
                  {job.error && (
                    <p role="alert" className="notice error">
                      {job.error}
                    </p>
                  )}
                </section>
              )}
              <ResizableWorkspace
                className={`lifecycle-workspace${node ? ' has-selection' : ''}`}
              >
                <aside className="panel lifecycle-palette">
                  <PanelResizeHandle side="left" label="節點清單" />
                  <h2>節點庫</h2>
                  <p className="muted">停留查看說明，點選節點開啟操作。</p>
                  <div className="palette-items">
                    {availableNodeGroups(
                      project.method,
                      project.mode,
                      flow,
                    ).map((group) => (
                      <section
                        className="palette-group"
                        key={group.label}
                        aria-label={group.label}
                      >
                        <h3>{group.label}</h3>
                        {group.kinds.map((kind) => {
                          const item = flow.nodes.find(
                            (n) => n.data.kind === kind,
                          );
                          const issue = nodeInsertionIssue(
                            kind,
                            project.method,
                            project.mode,
                            flow,
                          );
                          return (
                            <NodeHelp
                              key={kind}
                              kind={kind}
                              className="palette-help"
                              unavailableReason={!item ? issue : null}
                            >
                              <StudioButton
                                key={kind}
                                className="palette-item"
                                aria-label={
                                  item
                                    ? labels[kind]
                                    : `新增${labels[kind]}節點`
                                }
                                aria-pressed={!!item && selected === item.id}
                                disabled={!item && (!editable || !!issue)}
                                onClick={() => chooseLibraryNode(kind)}
                              >
                                <NodeIcon kind={kind} />
                                <span>{labels[kind]}</span>
                                {!item && !issue && <Plus size={13} />}
                              </StudioButton>
                            </NodeHelp>
                          );
                        })}
                      </section>
                    ))}
                  </div>
                </aside>
                <section className="panel lifecycle-canvas">
                  <div className="canvas-toolbar">
                    <strong>
                      {methods.find((m) => m.value === project.method)?.label} ·{' '}
                      {isTrain ? '訓練' : '檢測'}
                    </strong>
                    <div className="toolbar">
                      {job && !running && (
                        <StudioButton
                          className="secondary"
                          onClick={() => setResultsOpen(true)}
                        >
                          工作與結果
                        </StudioButton>
                      )}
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
                        canRun: isTrain
                          ? !!project.images.length
                          : !!inference.images.length,
                        canRunReference: !!project.golden_id,
                        mode: project.mode,
                      }}
                    >
                      <ReactFlow
                        key={`${project.id}:${project.method}:${project.mode}`}
                        nodes={flow.nodes.map((item) => ({
                          ...item,
                          selected: item.id === selected,
                        }))}
                        edges={flow.edges.map((edge) => ({
                          ...edge,
                          animated: false,
                        }))}
                        nodeTypes={nodeTypes}
                        onNodesChange={nodesChanged}
                        onEdgesChange={edgesChanged}
                        onConnect={(connection: Connection) =>
                          changeFlow({
                            ...flow,
                            edges: addEdge(connection, flow.edges),
                          })
                        }
                        onNodeClick={(_, item) => {
                          setSelected(item.id);
                          setShown(null);
                        }}
                        onPaneClick={() => {
                          setSelected(null);
                          setShown(null);
                        }}
                        nodesDraggable={!!editable}
                        nodesConnectable={!!editable}
                        deleteKeyCode={
                          editable ? ['Backspace', 'Delete'] : null
                        }
                        onBeforeDelete={({ nodes: removed, edges }) => {
                          if (!removed.length) return Promise.resolve(true);
                          if (!editable) return Promise.resolve(false);
                          const deletedEdges = new Set(
                            edges
                              .filter((edge) => edge.selected)
                              .map((edge) => edge.id),
                          );
                          const next = removed.reduce(
                            (current, item) =>
                              removeWorkflowNode(current, item.id),
                            flow,
                          );
                          changeFlow({
                            ...next,
                            edges: next.edges.filter(
                              (edge) => !deletedEdges.has(edge.id),
                            ),
                          });
                          setSelected(null);
                          setShown(null);
                          return Promise.resolve(false);
                        }}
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
                        {outputNode &&
                          !(
                            isTrain && outputNode.data.kind === 'validation'
                          ) && (
                            <NodeOutputAnchor nodeId={outputNode.id}>
                              {(isTrain &&
                                ![
                                  'train_input',
                                  'align',
                                  'crop',
                                  'preprocess',
                                  'image_adjust',
                                  'denoise',
                                  'grayscale',
                                  'clahe',
                                ].includes(outputNode.data.kind)) ||
                              outputNode.data.kind === 'memory_bank' ? (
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
                                    <p className="muted">
                                      {outputNode.data.kind ===
                                      'train_patchcore'
                                        ? '建庫輸出為特徵記憶庫，沒有獨立訓練圖片。可在上游查看 ROI 與前處理圖片。'
                                        : outputNode.data.kind ===
                                            'feature_extract'
                                          ? '輸出為局部特徵向量，沒有可直接顯示的訓練圖片。'
                                          : outputNode.data.kind === 'coreset'
                                            ? '輸出為代表性特徵及來源索引，沒有獨立圖片。'
                                            : outputNode.data.kind ===
                                                'memory_bank'
                                              ? '此節點輸出記憶庫資料；異常熱圖請查看 PatchCore 評分節點。'
                                              : '此階段顯示已完成的驗證或版本資料。'}
                                    </p>
                                    <p>
                                      {running
                                        ? `工作進度：${job?.stage || job?.status} · ${job?.progress}/${job?.total}`
                                        : '最近完成的產物／已保存設定'}
                                    </p>
                                    <details>
                                      <summary>產物詳情</summary>
                                      <pre className="metadata-json">
                                        {JSON.stringify(
                                          outputNode.data.kind === 'validation'
                                            ? validationJob
                                              ? {
                                                  status: validationJob.status,
                                                  progress:
                                                    validationJob.progress,
                                                  total: validationJob.total,
                                                  error: validationJob.error,
                                                  rules_saved:
                                                    validationJob.calibration
                                                      ?.job_id ===
                                                      validationJob.id ||
                                                    project.calibration
                                                      ?.job_id ===
                                                      validationJob.id,
                                                  results:
                                                    validationJob.calibration
                                                      ?.report?.results ||
                                                    validationJob.results,
                                                }
                                              : {
                                                  status:
                                                    '尚未執行校準；請按此節點的「校準」。',
                                                }
                                            : outputNode.data.kind === 'publish'
                                              ? methodVersions.map((v) => ({
                                                  id: v.id,
                                                  name: v.name,
                                                  valid: v.valid,
                                                }))
                                              : resourceArtifact
                                                ? {
                                                    artifact_id:
                                                      resourceArtifact.id,
                                                    artifact_status:
                                                      resourceArtifact.status,
                                                    artifact_created: time(
                                                      resourceArtifact.created,
                                                    ),
                                                    ...resourceArtifact.metadata,
                                                    ...(job?.kind ===
                                                      'training' &&
                                                    job.method ===
                                                      project.method &&
                                                    job.error
                                                      ? {
                                                          latest_training_error:
                                                            job.error,
                                                        }
                                                      : {}),
                                                  }
                                                : {
                                                    status:
                                                      '尚無已完成訓練產物',
                                                    error:
                                                      job?.kind ===
                                                        'training' &&
                                                      job.method ===
                                                        project.method
                                                        ? job.error
                                                        : undefined,
                                                  },
                                          null,
                                          2,
                                        )}
                                      </pre>
                                    </details>
                                  </div>
                                </section>
                              ) : (
                                <NodeOutputPreview
                                  key={`${outputNode.id}:${project.mode}`}
                                  kind={outputNode.data.kind}
                                  entries={outputEntries}
                                  running={
                                    running && job?.method === project.method
                                  }
                                  initialImageId={selectedImage}
                                  onClose={() => setShown(null)}
                                />
                              )}
                            </NodeOutputAnchor>
                          )}
                      </ReactFlow>
                    </NodeExecutionContext.Provider>
                  </div>
                  {!isTrain && version && (
                    <p className="version-lock-note">
                      <LockKeyhole size={15} />
                      {`「${version.name}」的模型、ROI、前處理與判定規則已固定`}
                    </p>
                  )}
                </section>
                <aside
                  className="panel lifecycle-inspector"
                  aria-label="節點操作"
                >
                  <PanelResizeHandle side="right" label="節點操作" />
                  <div className="inspector-heading">
                    <h2>
                      {node && <NodeIcon kind={node.data.kind} />}
                      {node ? labels[node.data.kind] : '節點操作'}
                    </h2>
                    {node && (
                      <StudioButton
                        className="secondary icon-button"
                        aria-label="關閉節點操作"
                        onClick={() => {
                          setSelected(null);
                          setShown(null);
                        }}
                      >
                        <X size={16} />
                      </StudioButton>
                    )}
                  </div>
                  <div className="inspector-body">
                    {node ? (
                      <>
                        <NodeDescription kind={node.data.kind} />
                        {[
                          'input',
                          'train_input',
                          'reference',
                          'crop',
                          'align',
                          'preprocess',
                          'image_adjust',
                          'denoise',
                          'grayscale',
                          'clahe',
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
                            selectedImage={
                              isTrain ? selectedImage : inference.imageId
                            }
                            inferenceSources={inferenceSources}
                            disabled={
                              locked || (!isTrain && node.data.kind !== 'input')
                            }
                            uploadProgress={uploadProgress}
                            modelMessage={health?.[project.method]?.message}
                            onUpload={() => uploadRef.current?.click()}
                            onFolder={() => folderRef.current?.click()}
                            onRemove={(asset) => setRemove([asset])}
                            onRemoveAll={setRemove}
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
                        {!isTrain && node.data.kind === 'input' && (
                          <div className="inference-input-controls">
                            <label htmlFor="inference-image">
                              待測圖片
                              <Choice
                                id="inference-image"
                                label="待測圖片"
                                value={inference.imageId}
                                onChange={setSelectedImage}
                                disabled={locked}
                                options={[
                                  { value: '', label: '請選擇圖片' },
                                  ...inference.images.map((i) => ({
                                    value: i.id,
                                    label: i.name,
                                  })),
                                ]}
                              />
                            </label>
                            <StudioButton
                              className="primary full"
                              disabled={
                                locked || !version?.valid || !inference.imageId
                              }
                              onClick={() => void runInference()}
                            >
                              <Play size={16} />
                              檢測目前圖片
                            </StudioButton>
                            <FlowImagePicker
                              label="批次檢測圖片"
                              images={inference.images}
                              selected={inference.imageIds}
                              disabled={locked}
                              onChange={(test) => {
                                setProject({
                                  ...project,
                                  image_sets: { ...project.image_sets, test },
                                });
                                setDirty(true);
                              }}
                            />
                            <StudioButton
                              className="secondary full"
                              disabled={
                                locked ||
                                !version?.valid ||
                                !inference.imageIds.length
                              }
                              onClick={() => void runInference('test')}
                            >
                              檢測選取圖片
                            </StudioButton>
                            {inference.images.length <
                              nodeImages(project, 'test').length && (
                              <p className="muted">
                                已排除此版本的訓練、校準及重複來源圖片。
                              </p>
                            )}
                          </div>
                        )}
                        <div className="toolbar inspector-actions">
                          {!(
                            isTrain &&
                            trainingNodeAction(node.data.kind) &&
                            node.data.kind !== 'memory_bank'
                          ) && (
                            <StudioButton
                              className="secondary"
                              disabled={locked}
                              onClick={() => void runUntil(node.id)}
                            >
                              <Play size={15} />
                              執行至此
                            </StudioButton>
                          )}
                          <StudioButton
                            className="secondary"
                            aria-expanded={shown === node.id}
                            onClick={() =>
                              setShown((current) =>
                                current === node.id ? null : node.id,
                              )
                            }
                          >
                            {shown === node.id ? '收合輸出' : '顯示輸出'}
                          </StudioButton>
                          {isTrain && (
                            <StudioButton
                              className="danger-quiet"
                              disabled={!editable}
                              aria-label="移除此節點"
                              onClick={() => {
                                changeFlow(removeWorkflowNode(flow, node.id));
                                setSelected(null);
                              }}
                            >
                              <Trash2 size={15} />
                            </StudioButton>
                          )}
                        </div>
                        {!isTrain && node.data.kind !== 'input' && (
                          <p className="muted">設定由檢測版本鎖定。</p>
                        )}
                      </>
                    ) : (
                      <p className="inspector-empty">點選節點以設定</p>
                    )}
                    {isTrain && (
                      <TrainingPanel
                        ref={trainingPanelRef}
                        key={`${project.id}:${project.method}`}
                        project={{ ...project, workflow: flow }}
                        selectedKind={node?.data.kind ?? null}
                        previewNodeId={
                          node?.data.kind === 'validation' ? node.id : null
                        }
                        previewOpen={
                          node?.data.kind === 'validation' && shown === node.id
                        }
                        onPreviewOpen={() => {
                          if (node?.data.kind === 'validation')
                            setShown(node.id);
                        }}
                        onPreviewClose={() => setShown(null)}
                        artifacts={methodArtifacts}
                        job={job}
                        disabled={locked}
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
                        onArtifact={selectTrainingArtifact}
                        onJob={rememberJob}
                        onBusyChange={(value) => {
                          setBusy(value);
                          actionLock.current = value;
                        }}
                        onRefresh={() => refreshResources()}
                        onImages={(image_sets) => {
                          setProject({ ...project, image_sets });
                          setDirty(true);
                        }}
                        onUpload={() => uploadRef.current?.click()}
                        onCalibrationUpload={() =>
                          calibrationUploadRef.current?.click()
                        }
                        onCalibrationFolder={() =>
                          calibrationFolderRef.current?.click()
                        }
                        onRemoveImages={setRemove}
                        onInference={() =>
                          void action(() =>
                            switchWorkspace(project.method, 'inference'),
                          )
                        }
                      />
                    )}
                  </div>
                </aside>
              </ResizableWorkspace>
            </>
          )}
          <Dialog open={resultsOpen} onOpenChange={setResultsOpen}>
            <DialogContent className="lifecycle-results-dialog">
              <DialogTitle>工作紀錄與檢測結果</DialogTitle>
              <DialogDescription>
                每次工作保留執行快照、版本及個別圖片失敗原因。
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
                              {decisionLabel(result.decision)} · {result.ms} ms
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
        open={deleteProjectOpen}
        onOpenChange={(open) => {
          if (!locked) setDeleteProjectOpen(open);
        }}
      >
        <DialogContent showCloseButton={!locked}>
          <DialogTitle>刪除此專案？</DialogTitle>
          <DialogDescription>
            「{project?.name}
            」刪除後將無法再開啟，其圖片、版本及檢測紀錄也會從工作站移除。
          </DialogDescription>
          {deleteProjectError && (
            <p role="alert" className="notice error">
              {deleteProjectError}
            </p>
          )}
          <div className="toolbar">
            <StudioButton
              className="secondary"
              disabled={locked}
              onClick={() => setDeleteProjectOpen(false)}
            >
              取消
            </StudioButton>
            <StudioButton
              className="danger-quiet"
              disabled={locked || !project}
              busy={busy}
              onClick={() =>
                void action(async () => {
                  setDeleteProjectError('');
                  try {
                    await deleteCurrentProject();
                  } catch (failure) {
                    setDeleteProjectError(
                      failure instanceof Error
                        ? failure.message
                        : String(failure),
                    );
                  }
                })
              }
            >
              確認刪除專案
            </StudioButton>
          </div>
        </DialogContent>
      </Dialog>
      <Dialog
        open={!!remove}
        onOpenChange={(open) => {
          if (!open) setRemove(null);
        }}
      >
        <DialogContent>
          <DialogTitle>
            {remove && remove.length > 1
              ? `全部刪除這 ${remove.length} 張圖片？`
              : '移除這張資料集圖片？'}
          </DialogTitle>
          <DialogDescription>
            {remove?.length === 1
              ? remove[0].name
              : `清單中的 ${remove?.length || 0} 張圖片`}{' '}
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
                    `/projects/${project.id}/images/remove-batch`,
                    'POST',
                    { image_ids: remove.map((image) => image.id) },
                  );
                  const next = await refreshDataset(project.id);
                  setSelectedImage(next.images[0]?.id || '');
                  setRemove(null);
                })
              }
            >
              {remove && remove.length > 1 ? '確認全部刪除' : '移除圖片'}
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
