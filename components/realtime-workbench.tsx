'use client';

import {
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from 'react';
import {
  Camera,
  Pencil,
  Play,
  RefreshCw,
  Square,
  Trash2,
  Upload,
  Video,
} from 'lucide-react';
import { api, type Project } from '@/lib/inspection';
import {
  errorText,
  pipelineLabels,
  type FramePayload,
  type Pipeline,
  type RealtimeSession,
} from '@/lib/custom-flow';
import StudioButton from '@/components/studio-button';
import AgentActivity from '@/components/agent-activity';
import { realtimeActivity, type Activity } from '@/lib/agent-activity';
import type { RealtimePreviewFrame } from '@/components/realtime-preview';
import {
  notifyAgentHandoff,
  registerAgentViewProvider,
  registerHandoffPreparer,
  resolveAgentAnchor,
} from '@/lib/agent-bridge';
import type { RunView } from '@/lib/agent-run';

export type RealtimeTaskSelection = {
  projectId: string;
  sessionId: string;
  requestId: string;
};

const isActive = (session: RealtimeSession | null) =>
  Boolean(
    session &&
    ['queued', 'starting', 'running', 'stopping', 'warming'].includes(
      session.status,
    ),
  );

type RealtimeVideo = {
  id: string;
  name: string;
  source?: 'local' | 'upload';
  path?: string;
};

// ---------------------------------------------------------------------------
// Agent bridge. Starting a session stays your click (handoff); the Agent only
// preselects the pipeline and video it suggests, which glow briefly.

type AgentField = 'pipeline' | 'source' | 'video';

type RealtimeAgentSetters = {
  setPipelines: Dispatch<SetStateAction<Pipeline[]>>;
  setPipelineId: Dispatch<SetStateAction<string>>;
  setSourceKind: Dispatch<SetStateAction<'camera' | 'video'>>;
  setVideos: Dispatch<SetStateAction<RealtimeVideo[]>>;
  setVideo: Dispatch<SetStateAction<RealtimeVideo | null>>;
  setAgentFields: Dispatch<SetStateAction<AgentField[]>>;
};

type RealtimeAgentApi = RealtimeAgentSetters & {
  project: Project | null;
  initialized: boolean;
  active: boolean;
  busy: boolean;
  pipelines: Pipeline[];
  pipelineId: string;
  sourceKind: 'camera' | 'video';
  cameraDriver: 'flir' | 'usb';
  cameraIndex: number;
  videos: RealtimeVideo[];
  video: RealtimeVideo | null;
  session: RealtimeSession | null;
};

const wait = (ms: number) =>
  new Promise<void>((resolve) => setTimeout(resolve, ms));

async function until(check: () => boolean, timeout = 3000) {
  const deadline = Date.now() + timeout;
  while (!check()) {
    if (Date.now() > deadline) return false;
    await wait(30);
  }
  return true;
}

function useRealtimeAgent(
  agent: RefObject<RealtimeAgentApi | null>,
  root: RefObject<HTMLElement | null>,
) {
  useEffect(() => {
    function view(): Partial<RunView> {
      const state = agent.current;
      if (!state?.project) return {};
      // Hidden workbenches only report a running session, to keep requests small.
      const visible = !!root.current && root.current.offsetParent !== null;
      if (!visible && !state.active) return {};
      const pipeline = state.pipelines.find(
        (item) => item.id === state.pipelineId,
      );
      return {
        realtime: {
          pipeline: pipeline ? `${pipeline.name} v${pipeline.version}` : null,
          pipeline_id: pipeline?.id ?? null,
          pipelines: state.pipelines.length,
          source: state.sourceKind,
          ...(state.sourceKind === 'video'
            ? {
                video: state.video?.name ?? null,
                video_id: state.video?.id ?? null,
                videos: state.videos.length,
              }
            : { camera: `${state.cameraDriver}#${state.cameraIndex}` }),
          ...(state.session
            ? {
                session_id: state.session.id,
                session: state.session.status,
                processed: state.session.processed_frames,
              }
            : {}),
          ...(visible ? {} : { hidden: true }),
        },
      };
    }

    async function prepareStart(prefill: Record<string, string>) {
      await until(() => agent.current?.initialized === true, 6000);
      const state = agent.current;
      if (!state?.project) return null;
      const projectId = state.project.id;
      const edited: AgentField[] = [];
      // A running session or a pending request locks the controls; only
      // spotlight the button then.
      if (!state.active && !state.busy) {
        const pipelineId = (prefill.pipeline ?? '').trim();
        if (pipelineId && pipelineId !== state.pipelineId) {
          let saved = state.pipelines;
          if (!saved.some((item) => item.id === pipelineId))
            saved = await api<Pipeline[]>(`/projects/${projectId}/pipelines`)
              .then((items) => {
                state.setPipelines(items);
                return items;
              })
              .catch(() => saved);
          if (saved.some((item) => item.id === pipelineId)) {
            state.setPipelineId(pipelineId);
            edited.push('pipeline');
          }
        }
        const videoId = (prefill.video ?? '').trim();
        if (
          videoId &&
          (state.sourceKind !== 'video' || state.video?.id !== videoId)
        ) {
          let known = state.videos;
          if (!known.some((item) => item.id === videoId))
            known = await api<RealtimeVideo[]>(
              `/projects/${projectId}/realtime/videos`,
            )
              .then((items) => {
                state.setVideos((current) => [
                  ...current,
                  ...items.filter(
                    (item) => !current.some((entry) => entry.id === item.id),
                  ),
                ]);
                return items;
              })
              .catch(() => known);
          const found = known.find((item) => item.id === videoId);
          if (found) {
            if (state.sourceKind !== 'video') edited.push('source');
            state.setSourceKind('video');
            state.setVideo(found);
            edited.push('video');
          }
        }
        if (edited.length) state.setAgentFields(edited);
      }
      await until(() => resolveAgentAnchor('realtime.start') !== null, 1200);
      resolveAgentAnchor('realtime.start')?.scrollIntoView({
        block: 'nearest',
        behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches
          ? 'auto'
          : 'smooth',
      });
      return 'realtime.start';
    }

    const disposers = [
      registerAgentViewProvider('realtime', view),
      registerHandoffPreparer('realtime.start', prepareStart),
    ];
    return () => disposers.forEach((dispose) => dispose());
  }, [agent, root]);
}

function MetricValues({ values }: { values: Record<string, unknown> }) {
  const items = Object.entries(values).flatMap(([node, value]) =>
    value && typeof value === 'object' && !Array.isArray(value)
      ? Object.entries(value).map(([key, metric]) => ({ node, key, metric }))
      : [{ node, key: node, metric: value }],
  );
  return (
    <div className="cf-metrics">
      {items.map(({ node, key, metric }) => {
        const structured = metric !== null && typeof metric === 'object';
        return (
          <div
            className={`cf-metric${structured ? ' cf-metric-structured' : ''}`}
            key={`${node}-${key}`}
          >
            <small title={node}>{key}</small>
            {structured && !Array.isArray(metric) ? (
              <dl>
                {Object.entries(metric).map(([name, value]) => (
                  <div key={name}>
                    <dt>{name}</dt>
                    <dd>
                      {value !== null && typeof value === 'object' ? (
                        <pre>{JSON.stringify(value, null, 2)}</pre>
                      ) : (
                        String(value)
                      )}
                    </dd>
                  </div>
                ))}
              </dl>
            ) : structured ? (
              <pre>{JSON.stringify(metric, null, 2)}</pre>
            ) : (
              <strong>
                {typeof metric === 'string' || typeof metric === 'number'
                  ? String(metric)
                  : JSON.stringify(metric)}
              </strong>
            )}
          </div>
        );
      })}
    </div>
  );
}

function RealtimePanel({
  project,
  onEditPipeline,
  pipelineRevision = 0,
  onPipelinesChanged,
  selectionRequest,
  onSessionChange,
  onActivityChange,
  onPreviewChange,
  taskSelection,
  onTaskSelectionConsumed,
}: {
  project: Project | null;
  onEditPipeline?: (id: string) => void;
  pipelineRevision?: number;
  onPipelinesChanged?: () => void;
  selectionRequest?: { projectId: string; id: string } | null;
  onSessionChange?: (session: RealtimeSession | null) => void;
  onActivityChange?: (projectId: string, activity: Activity | null) => void;
  onPreviewChange?: (preview: RealtimePreviewFrame | null) => void;
  taskSelection?: RealtimeTaskSelection | null;
  onTaskSelectionConsumed?: (selection: RealtimeTaskSelection) => void;
}) {
  const [pipelines, setPipelines] = useState<Pipeline[]>([]);
  const [pipelineId, setPipelineId] = useState('');
  const [sourceKind, setSourceKind] = useState<'camera' | 'video'>('video');
  const [cameraDriver, setCameraDriver] = useState<'flir' | 'usb'>('flir');
  const [cameraIndex, setCameraIndex] = useState(0);
  const [videos, setVideos] = useState<RealtimeVideo[]>([]);
  const [video, setVideo] = useState<RealtimeVideo | null>(null);
  const [localVideoPath, setLocalVideoPath] = useState('');
  const [session, setSession] = useState<RealtimeSession | null>(null);
  const [display, setDisplay] = useState<{
    url: string;
    payload: FramePayload;
    receivedAt: number;
    preview: RealtimePreviewFrame;
  } | null>(null);
  const imageUrl = useRef<string | null>(null);
  const previewOwner = useRef<string | null>(null);
  const [busy, setBusy] = useState<
    'load' | 'start' | 'stop' | 'upload' | 'link' | 'delete' | null
  >(null);
  const [error, setError] = useState('');
  const [now, setNow] = useState(0);
  // Controls the Agent just preselected for a handoff; they glow briefly.
  const [agentFields, setAgentFields] = useState<AgentField[]>([]);
  const uploadRef = useRef<HTMLInputElement>(null);
  const rootRef = useRef<HTMLElement>(null);
  const agentRef = useRef<RealtimeAgentApi | null>(null);
  const seenPipelineRevision = useRef(pipelineRevision);
  const active = isActive(session);
  const stale = Boolean(
    display && (!active || now - display.receivedAt > 3000),
  );
  // While running, show the backend's MJPEG stream (every processed frame);
  // afterwards, or if the stream cannot load, keep the last polled frame.
  const [streamFailed, setStreamFailed] = useState<string | null>(null);
  const streamUrl =
    session?.status === 'running' &&
    display?.preview.sessionId === session.id &&
    streamFailed !== session.id
      ? `/api/realtime/sessions/${session.id}/stream`
      : null;
  const eventHistory = session?.event_history ?? [];
  const showResults = Boolean(display || eventHistory.length);
  const projectId = project?.id;
  const [initialized, setInitialized] = useState(false);
  const acceptTaskSession = useEffectEvent(
    (next: RealtimeSession, selection: RealtimeTaskSelection) => {
      if (previewOwner.current !== next.id) {
        previewOwner.current = next.id;
        if (imageUrl.current) URL.revokeObjectURL(imageUrl.current);
        imageUrl.current = null;
        setDisplay(null);
      }
      setError('');
      setSession(next);
      setPipelineId(next.pipeline_id);
      setSourceKind(next.source.kind);
      if (next.source.kind === 'video') {
        setVideo(
          videos.find((item) => item.id === next.source.video_id) ?? null,
        );
      }
      onTaskSelectionConsumed?.(selection);
    },
  );
  useEffect(() => {
    if (
      !initialized ||
      taskSelection?.projectId !== projectId ||
      !taskSelection
    )
      return;
    const controller = new AbortController();
    void api<RealtimeSession>(
      `/realtime/sessions/${taskSelection.sessionId}`,
      'GET',
      undefined,
      controller.signal,
    )
      .then((next) => {
        if (controller.signal.aborted || next.project_id !== projectId) return;
        acceptTaskSession(next, taskSelection);
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted)
          setError(
            reason instanceof Error ? reason.message : '無法讀取影片工作',
          );
      });
    return () => controller.abort();
  }, [projectId, taskSelection, initialized]);
  const [handledSelection, setHandledSelection] = useState('');
  const pendingSelection =
    selectionRequest?.projectId === projectId &&
    selectionRequest?.id !== handledSelection;
  const operationActivity = useMemo<Activity | null>(() => {
    const operations = {
      load: '讀取應用流程',
      start: '提交檢測工作',
      stop: '提交停止要求',
      upload: '上傳並驗證影片',
      link: '驗證本機影片',
      delete: '刪除保存項目',
    };
    if (busy)
      return {
        scope: '專案操作',
        phase: busy,
        label: operations[busy],
        tone: 'working',
      };
    if (error)
      return {
        scope: '專案操作',
        phase: 'error',
        label: '影片工作需要處理',
        detail: error,
        tone: 'error',
      };
    if (!initialized)
      return {
        scope: '專案操作',
        phase: 'loading',
        label: '讀取影片工作狀態',
        tone: 'working',
      };
    if (pendingSelection)
      return {
        scope: '專案操作',
        phase: 'selecting_application',
        label: active ? '等待目前檢測停止後選用新應用' : '選用剛保存的應用版本',
        tone: active ? 'idle' : 'working',
      };
    return null;
  }, [active, busy, error, initialized, pendingSelection]);

  useEffect(() => {
    onSessionChange?.(session);
  }, [onSessionChange, session]);
  useEffect(() => {
    onPreviewChange?.(display?.preview ?? null);
  }, [display, onPreviewChange]);
  useEffect(() => {
    if (projectId) onActivityChange?.(projectId, operationActivity);
  }, [onActivityChange, operationActivity, projectId]);

  useEffect(() => {
    const controller = new AbortController();
    if (!projectId) return;
    void Promise.allSettled([
      api<Pipeline[]>(
        `/projects/${projectId}/pipelines`,
        'GET',
        undefined,
        controller.signal,
      ),
      api<RealtimeSession[]>(
        '/realtime/sessions',
        'GET',
        undefined,
        controller.signal,
      ),
      api<RealtimeVideo[]>(
        `/projects/${projectId}/realtime/videos`,
        'GET',
        undefined,
        controller.signal,
      ),
    ]).then(([flows, sessions, savedVideos]) => {
      if (controller.signal.aborted) return;
      setInitialized(true);
      if (flows.status === 'fulfilled') {
        setPipelines(flows.value);
        setPipelineId(flows.value[0]?.id ?? '');
      }
      if (savedVideos.status === 'fulfilled') {
        setVideos((items) => [
          ...items,
          ...savedVideos.value.filter(
            (video) => !items.some((item) => item.id === video.id),
          ),
        ]);
        setVideo((current) => current ?? savedVideos.value[0] ?? null);
      }
      if (sessions.status === 'fulfilled') {
        const existing = sessions.value.find(
          (item) => item.project_id === projectId && isActive(item),
        );
        if (existing) {
          setSession(existing);
          setPipelineId(existing.pipeline_id);
          setSourceKind(existing.source.kind);
          if (existing.source.kind === 'camera') {
            setCameraDriver(existing.source.driver ?? 'usb');
            setCameraIndex(existing.source.index ?? 0);
          }
          if (
            existing.source.kind === 'video' &&
            savedVideos.status === 'fulfilled'
          )
            setVideo(
              savedVideos.value.find(
                (item) => item.id === existing.source.video_id,
              ) ?? null,
            );
        }
      }
      const failures = [flows, sessions, savedVideos].filter(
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
  }, [projectId]);

  useEffect(() => {
    if (!initialized || !pendingSelection || !selectionRequest || active)
      return;
    const controller = new AbortController();
    void api<Pipeline[]>(
      `/projects/${projectId}/pipelines`,
      'GET',
      undefined,
      controller.signal,
    )
      .then((saved) => {
        if (controller.signal.aborted) return;
        if (!saved.some((item) => item.id === selectionRequest.id))
          throw Error('找不到剛保存的應用版本，請重新載入。');
        setHandledSelection(selectionRequest.id);
        setPipelines(saved);
        setPipelineId(selectionRequest.id);
        setSession(null);
        setDisplay(null);
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(errorText(reason));
      });
    return () => controller.abort();
  }, [active, initialized, pendingSelection, projectId, selectionRequest]);

  useEffect(() => {
    if (seenPipelineRevision.current === pipelineRevision) return;
    seenPipelineRevision.current = pipelineRevision;
    if (!projectId) return;
    void api<Pipeline[]>(`/projects/${projectId}/pipelines`)
      .then((saved) => {
        setPipelines(saved);
        setPipelineId((current) =>
          saved.some((item) => item.id === current)
            ? current
            : (saved[0]?.id ?? ''),
        );
      })
      .catch((reason: unknown) => setError(errorText(reason)));
  }, [pipelineRevision, projectId]);

  const sessionId = session?.id;
  useEffect(() => {
    if (!sessionId) return;
    previewOwner.current = sessionId;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let shownFrame = -1;
    async function poll() {
      try {
        const latest = await api<RealtimeSession>(
          `/realtime/sessions/${sessionId}`,
          'GET',
          undefined,
          controller.signal,
        );
        if (controller.signal.aborted || previewOwner.current !== sessionId)
          return;
        setSession(latest);
        setNow(Date.now());
        if (latest.last_result && latest.frame_id !== shownFrame) {
          const response = await fetch(
            `/api/realtime/sessions/${sessionId}/frame?frame_id=${latest.last_result.frame.frame_id}`,
            { signal: controller.signal },
          );
          if (response.ok) {
            const blob = await response.blob();
            if (controller.signal.aborted || previewOwner.current !== sessionId)
              return;
            const url = URL.createObjectURL(blob);
            const prior = imageUrl.current;
            imageUrl.current = url;
            const receivedAt = Date.now();
            setDisplay({
              url,
              payload: latest.last_result,
              receivedAt,
              preview: {
                projectId: latest.project_id,
                sessionId: latest.id,
                frameId: latest.last_result.frame.frame_id,
                blob,
                receivedAt,
              },
            });
            shownFrame = latest.frame_id;
            if (prior) URL.revokeObjectURL(prior);
          } else if (response.status !== 409 && response.status !== 404) {
            throw new Error(`預覽影像讀取失敗（HTTP ${response.status}）`);
          }
        }
        if (isActive(latest)) timer = setTimeout(() => void poll(), 300);
      } catch (reason) {
        if (!controller.signal.aborted) {
          setError(errorText(reason));
          setNow(Date.now());
          timer = setTimeout(() => void poll(), 1500);
        }
      }
    }
    void poll();
    return () => {
      controller.abort();
      if (timer) clearTimeout(timer);
    };
  }, [sessionId]);

  useEffect(
    () => () => {
      if (imageUrl.current) URL.revokeObjectURL(imageUrl.current);
    },
    [],
  );

  // State setters never change; capture them once for the Agent bridge.
  const [setters] = useState<RealtimeAgentSetters>(() => ({
    setPipelines,
    setPipelineId,
    setSourceKind,
    setVideos,
    setVideo,
    setAgentFields,
  }));
  useLayoutEffect(() => {
    agentRef.current = {
      ...setters,
      project,
      initialized,
      active,
      busy: busy !== null,
      pipelines,
      pipelineId,
      sourceKind,
      cameraDriver,
      cameraIndex,
      videos,
      video,
      session,
    };
  });
  useRealtimeAgent(agentRef, rootRef);
  useEffect(() => {
    if (!agentFields.length) return;
    const timer = setTimeout(() => setAgentFields([]), 6000);
    return () => clearTimeout(timer);
  }, [agentFields]);
  const agentEdit = (field: AgentField) =>
    agentFields.includes(field) ? 'changed' : undefined;

  async function reload() {
    if (!project) return;
    setBusy('load');
    setError('');
    try {
      const saved = await api<Pipeline[]>(`/projects/${project.id}/pipelines`);
      setPipelines(saved);
      if (pendingSelection && selectionRequest && !active) {
        if (!saved.some((item) => item.id === selectionRequest.id))
          throw Error('找不到剛保存的應用版本，請確認該版本仍存在後重新載入。');
        setPipelineId(selectionRequest.id);
        setHandledSelection(selectionRequest.id);
        setSession(null);
        setDisplay(null);
      } else if (!saved.some((item) => item.id === pipelineId))
        setPipelineId(saved[0]?.id ?? '');
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
    }
  }

  async function deleteSelectedPipeline() {
    if (!project) return;
    const selectedPipeline = pipelines.find((item) => item.id === pipelineId);
    if (
      !selectedPipeline ||
      !window.confirm(
        `確定刪除「${selectedPipeline.name}」v${selectedPipeline.version}？此版本將無法再檢測。`,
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
      const remaining = pipelines.filter(
        (item) => item.id !== selectedPipeline.id,
      );
      setPipelines(remaining);
      setPipelineId(remaining[0]?.id ?? '');
      onPipelinesChanged?.();
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
    }
  }

  async function upload(file: File) {
    if (!project) return;
    setBusy('upload');
    setError('');
    try {
      const form = new FormData();
      form.append('file', file);
      const uploaded = await api<RealtimeVideo>(
        `/projects/${project.id}/realtime/videos`,
        'POST',
        form,
      );
      setVideos((items) => [
        uploaded,
        ...items.filter((item) => item.id !== uploaded.id),
      ]);
      setVideo(uploaded);
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
      if (uploadRef.current) uploadRef.current.value = '';
    }
  }

  async function linkLocalVideo() {
    if (!project || !localVideoPath.trim()) return;
    setBusy('link');
    setError('');
    try {
      const linked = await api<RealtimeVideo>(
        `/projects/${project.id}/realtime/videos/local`,
        'POST',
        { path: localVideoPath.trim() },
      );
      setVideos((items) => [
        linked,
        ...items.filter((item) => item.id !== linked.id),
      ]);
      setVideo(linked);
      setLocalVideoPath('');
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
    }
  }

  async function start() {
    if (!project) return;
    setBusy('start');
    setError('');
    try {
      const created = await api<RealtimeSession>(
        `/projects/${project.id}/realtime`,
        'POST',
        {
          pipeline_id: pipelineId,
          source:
            sourceKind === 'camera'
              ? { kind: 'camera', driver: cameraDriver, index: cameraIndex }
              : { kind: 'video', video_id: video?.id },
        },
      );
      if (imageUrl.current) {
        URL.revokeObjectURL(imageUrl.current);
        imageUrl.current = null;
      }
      previewOwner.current = created.id;
      setDisplay(null);
      setSession(created);
      setNow(Date.now());
      notifyAgentHandoff('realtime.start', {
        session_id: created.id,
        pipeline_id: created.pipeline_id,
      });
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
    }
  }

  async function stop() {
    if (!session) return;
    setBusy('stop');
    setError('');
    try {
      setSession(
        await api<RealtimeSession>(
          `/realtime/sessions/${session.id}/stop`,
          'POST',
          {},
        ),
      );
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
    }
  }

  const chainNodes = pipelines.find(
    (item) => item.id === (session?.pipeline_id ?? pipelineId),
  )?.nodes;
  if (!project)
    return (
      <section className="cf-workbench">
        <h2>Real-time 即時檢測</h2>
        <p>請先選擇專案</p>
      </section>
    );
  return (
    <section
      ref={rootRef}
      className="cf-workbench cf-realtime"
      aria-label="Real-time 即時檢測"
    >
      <header className="cf-toolbar">
        <div>
          <h2>
            <Camera size={23} /> Real-time 即時檢測
          </h2>
        </div>
        <div className="cf-row cf-wrap">
          <label
            className="cf-inline-label"
            data-agent-anchor="realtime.pipeline"
            data-agent-edit={agentEdit('pipeline')}
            data-agent-badge="J.A.R.V.I.S. 已選"
          >
            檢測流程
            <select
              value={pipelineId}
              onChange={(event) => setPipelineId(event.target.value)}
              disabled={active || busy !== null}
            >
              <option value="">選擇保存的流程</option>
              {pipelines.map((pipeline) => (
                <option key={pipeline.id} value={pipeline.id}>
                  {pipeline.name} · v{pipeline.version}
                </option>
              ))}
            </select>
          </label>
          <StudioButton
            type="button"
            onClick={() => void reload()}
            busy={busy === 'load'}
            disabled={active || busy !== null}
          >
            <RefreshCw size={14} /> 更新流程清單
          </StudioButton>
          {onEditPipeline && (
            <StudioButton
              type="button"
              onClick={() => onEditPipeline(pipelineId)}
              disabled={!pipelineId || active || busy !== null}
            >
              <Pencil size={14} /> 修改流程
            </StudioButton>
          )}
          <StudioButton
            type="button"
            className="danger-quiet"
            onClick={() => void deleteSelectedPipeline()}
            busy={busy === 'delete'}
            disabled={!pipelineId || active || busy !== null}
          >
            <Trash2 size={14} /> 刪除流程
          </StudioButton>
        </div>
      </header>
      {!pipelines.length && <p className="cf-hint">尚未保存檢測流程</p>}
      <div className="cf-realtime-controls">
        <fieldset disabled={active || busy !== null} className="cf-row cf-wrap">
          <label
            data-agent-anchor="realtime.source"
            data-agent-edit={agentEdit('source')}
            data-agent-badge="J.A.R.V.I.S. 已選"
          >
            取像來源
            <select
              value={sourceKind}
              onChange={(event) =>
                setSourceKind(event.target.value as 'camera' | 'video')
              }
            >
              <option value="camera">工作站相機</option>
              <option value="video">影片逐格回放</option>
            </select>
          </label>
          {sourceKind === 'camera' ? (
            <>
              <label>
                相機驅動
                <select
                  value={cameraDriver}
                  onChange={(event) =>
                    setCameraDriver(event.target.value as 'flir' | 'usb')
                  }
                >
                  <option value="flir">FLIR Blackfly（Spinnaker）</option>
                  <option value="usb">一般 USB 相機（OpenCV）</option>
                </select>
              </label>
              <label>
                相機索引
                <input
                  type="number"
                  min={0}
                  max={32}
                  value={cameraIndex}
                  onChange={(event) =>
                    setCameraIndex(Number(event.target.value))
                  }
                />
              </label>
            </>
          ) : (
            <>
              <input
                className="sr-only"
                type="file"
                accept="video/*"
                ref={uploadRef}
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (file) void upload(file);
                }}
              />
              <StudioButton
                type="button"
                data-agent-anchor="realtime.upload-video"
                onClick={() => uploadRef.current?.click()}
                busy={busy === 'upload'}
              >
                <Upload size={14} /> 上傳影片
              </StudioButton>
              <label>
                本機影片路徑
                <input
                  type="text"
                  value={localVideoPath}
                  onChange={(event) => setLocalVideoPath(event.target.value)}
                  placeholder="C:\Users\user\Desktop\test\video.avi"
                />
              </label>
              <StudioButton
                type="button"
                data-agent-anchor="realtime.link-video"
                onClick={() => void linkLocalVideo()}
                busy={busy === 'link'}
                disabled={!localVideoPath.trim()}
              >
                使用本機影片
              </StudioButton>
              <label
                data-agent-anchor="realtime.video"
                data-agent-edit={agentEdit('video')}
                data-agent-badge="J.A.R.V.I.S. 已選"
              >
                可用影片
                <select
                  value={video?.id ?? ''}
                  onChange={(event) =>
                    setVideo(
                      videos.find((item) => item.id === event.target.value) ??
                        null,
                    )
                  }
                >
                  <option value="">請選擇影片</option>
                  {videos.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.source === 'local' ? '本機 · ' : ''}
                      {item.name}
                    </option>
                  ))}
                </select>
              </label>
            </>
          )}
        </fieldset>
        <div className="cf-row">
          <StudioButton
            type="button"
            className="primary"
            data-agent-anchor="realtime.start"
            onClick={() => void start()}
            busy={busy === 'start'}
            disabled={
              active ||
              busy !== null ||
              !pipelineId ||
              pendingSelection ||
              (sourceKind === 'video' && !video)
            }
          >
            <Play size={15} /> 開始檢測
          </StudioButton>
          <StudioButton
            type="button"
            className="danger-quiet"
            data-agent-anchor="realtime.stop"
            onClick={() => void stop()}
            busy={busy === 'stop'}
            disabled={
              !active || session?.status === 'stopping' || busy !== null
            }
          >
            <Square size={15} />
            {session?.status === 'stopping' ? '停止中' : '停止檢測'}
          </StudioButton>
        </div>
      </div>
      <output className="sr-only">
        {agentFields.length
          ? `J.A.R.V.I.S. 已為你選好${agentFields
              .map((field) =>
                field === 'pipeline'
                  ? '檢測流程'
                  : field === 'video'
                    ? '影片'
                    : '取像來源',
              )
              .join('、')}，確認後按「開始檢測」`
          : ''}
      </output>
      {error && (
        <p className="cf-error" role="alert">
          {error}
        </p>
      )}
      {session?.error && (
        <p className="cf-error" role="alert">
          檢測已中止：{session.error}。下方保留最後成功結果。
        </p>
      )}
      {pendingSelection && (
        <p className="cf-hint">
          {active ? '停止檢測後即套用新版本' : '正在選用新版本…'}
        </p>
      )}
      {session && <AgentActivity activity={realtimeActivity(session)} />}
      {operationActivity && <AgentActivity activity={operationActivity} />}
      {session && (
        <output className="cf-row cf-wrap cf-session-status">
          <span>處理 {session.processed_frames} 幀</span>
          <span>丟棄 {session.dropped_frames} 幀</span>
          {display?.payload.node_timings_ms && (
            <span>
              本幀流程耗時{' '}
              {Object.values(display.payload.node_timings_ms)
                .reduce((sum, duration) => sum + duration, 0)
                .toFixed(1)}{' '}
              ms
            </span>
          )}
          <span>執行 {Math.round(session.elapsed_ms / 1000)} 秒</span>
          {session.elapsed_ms > 0 && (
            <span>
              平均處理{' '}
              {((session.processed_frames * 1000) / session.elapsed_ms).toFixed(
                1,
              )}{' '}
              幀／秒（含啟動時間）
            </span>
          )}
        </output>
      )}
      <div
        className={`cf-realtime-grid${showResults ? '' : ' cf-realtime-grid-empty'}`}
      >
        <div className="cf-live-preview" data-agent-anchor="realtime.preview">
          {display ? (
            <>
              {/* eslint-disable-next-line next/no-img-element -- Exact backend JPEG is tied to the displayed inference frame, never optimized or cached. */}
              <img
                src={streamUrl ?? display.url}
                onError={() => {
                  if (streamUrl && session) setStreamFailed(session.id);
                }}
                alt={`檢測影格 ${display.payload.frame.frame_id}，包含產品框、追蹤編號及分類結果`}
              />
              <div className={`cf-frame-caption ${stale ? 'stale' : ''}`}>
                影格 #{display.payload.frame.frame_id}
                {stale && ' · 保留畫面（非即時更新）'}
              </div>
            </>
          ) : (
            <div className="cf-preview-empty">
              {sourceKind === 'camera' ? (
                <Camera size={44} />
              ) : (
                <Video size={44} />
              )}
              {active ? (
                <p>正在準備取像與執行流程…</p>
              ) : (
                session && <p>此工作沒有可用的預覽影像。</p>
              )}
            </div>
          )}
        </div>
        {showResults && (
          <aside className="cf-live-results">
            {display && Object.keys(display.payload.metrics).length > 0 && (
              <>
                <h3>節點指標</h3>
                <MetricValues values={display.payload.metrics} />
              </>
            )}
            {display && display.payload.objects.length > 0 && (
              <>
                <h3>產品</h3>
                <div className="cf-object-list">
                  {display.payload.objects.map((object) => (
                    <div key={object.object_id}>
                      <strong>
                        {object.decision_label ??
                          object.classification?.label ??
                          object.label}
                      </strong>
                      <small>
                        ID {object.track_id ?? object.object_id} ·{' '}
                        {Math.round(
                          (object.classification?.confidence ??
                            object.confidence) * 100,
                        )}
                        %{!object.observed && ' · 暫失觀測'}
                      </small>
                      {object.route && <small>分流：{object.route}</small>}
                      {object.reason && <small>{object.reason}</small>}
                    </div>
                  ))}
                </div>
              </>
            )}
            {display && display.payload.events.length > 0 && (
              <>
                <h3>當次事件</h3>
                <pre>{JSON.stringify(display.payload.events, null, 2)}</pre>
              </>
            )}
            {session && eventHistory.length > 0 && (
              <details>
                <summary>
                  近期事件（最多 256 筆）
                  {session.events_omitted
                    ? ` · 已省略 ${session.events_omitted} 筆`
                    : ''}
                </summary>
                <pre>{JSON.stringify(eventHistory, null, 2)}</pre>
              </details>
            )}
            {display && (
              <details>
                <summary>檢視完整影格輸出</summary>
                <pre>{JSON.stringify(display.payload, null, 2)}</pre>
              </details>
            )}
          </aside>
        )}
      </div>
      {!!chainNodes?.length && (
        <section aria-label="影片流程執行紀錄">
          <h3>影片流程執行紀錄</h3>
          {display && (
            <p className="cf-hint">影格 #{display.payload.frame.frame_id}</p>
          )}
          <div className="cf-execution-chain">
            {chainNodes.map((node, index) => {
              const duration = display?.payload.node_timings_ms?.[node.id];
              return (
                <div
                  key={node.id}
                  className={duration === undefined ? '' : 'executed'}
                >
                  <strong>
                    {index + 1}.{' '}
                    {node.data.label ?? pipelineLabels[node.data.kind]}
                  </strong>
                  <small>
                    {duration === undefined
                      ? '等待影格結果'
                      : `已完成 · ${duration.toFixed(1)} ms`}
                  </small>
                </div>
              );
            })}
          </div>
        </section>
      )}
    </section>
  );
}

export default function RealtimeWorkbench({
  project,
  onEditPipeline,
  pipelineRevision,
  onPipelinesChanged,
  selectionRequest,
  onSessionChange,
  onActivityChange,
  onPreviewChange,
  taskSelection,
  onTaskSelectionConsumed,
}: {
  project: Project | null;
  onEditPipeline?: (id: string) => void;
  pipelineRevision?: number;
  onPipelinesChanged?: () => void;
  selectionRequest?: { projectId: string; id: string } | null;
  onSessionChange?: (session: RealtimeSession | null) => void;
  onActivityChange?: (projectId: string, activity: Activity | null) => void;
  onPreviewChange?: (preview: RealtimePreviewFrame | null) => void;
  taskSelection?: RealtimeTaskSelection | null;
  onTaskSelectionConsumed?: (selection: RealtimeTaskSelection) => void;
}) {
  return (
    <RealtimePanel
      key={project?.id ?? 'none'}
      project={project}
      onEditPipeline={onEditPipeline}
      pipelineRevision={pipelineRevision}
      onPipelinesChanged={onPipelinesChanged}
      selectionRequest={selectionRequest}
      onSessionChange={onSessionChange}
      onActivityChange={onActivityChange}
      onPreviewChange={onPreviewChange}
      taskSelection={taskSelection}
      onTaskSelectionConsumed={onTaskSelectionConsumed}
    />
  );
}
