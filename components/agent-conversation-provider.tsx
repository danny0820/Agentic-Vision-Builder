'use client';

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type Dispatch,
  type ReactNode,
  type SetStateAction,
  type SyntheticEvent,
} from 'react';
import { useAgentRun, type AgentRunController } from '@/hooks/use-agent-run';
import { AgentOperatingLayer } from '@/components/agent-operating-layer';
import { api, type Project } from '@/lib/inspection';
import { isRunActive, type RunSnapshot } from '@/lib/agent-run';
import type { AgentConfig } from '@/lib/agent';

type Attachment = { id: string; file: File; url: string };
// Local previews of the reference images sent with a request; the file is
// kept so 重新執行 can send the same images again.
export type SentImage = { name: string; url: string; file: File };
// The request being started, shown before its run snapshot arrives.
export type OutgoingRequest = { message: string; images: SentImage[] };

function sentImage(item: Attachment): SentImage {
  return { name: item.file.name, url: item.url, file: item.file };
}

const ProjectScope = createContext('none');
// Drafts (prompt, attachments, notices) belong to the project they were
// written for, like the conversation itself.
function useScopedState<T>(initial: T): [T, Dispatch<SetStateAction<T>>] {
  const key = useContext(ProjectScope);
  const [seed] = useState(initial);
  const [states, setStates] = useState<Record<string, T>>({});
  const value = Object.hasOwn(states, key) ? states[key] : seed;
  const setValue: Dispatch<SetStateAction<T>> = useCallback(
    (next) => {
      setStates((current) => {
        const previous = Object.hasOwn(current, key) ? current[key] : seed;
        return {
          ...current,
          [key]:
            typeof next === 'function'
              ? (next as (value: T) => T)(previous)
              : next,
        };
      });
    },
    [key, seed],
  );
  return [value, setValue];
}

// Whether Gemini may look at project and label images. It is a standing
// preference, so it survives reloads and is shared by every conversation.
const ALLOW_IMAGES_KEY = 'inspectflow:agent-allow-images';
const allowImagesListeners = new Set<() => void>();
let allowImagesFallback = false;
function readAllowImages() {
  try {
    const stored = globalThis.localStorage?.getItem(ALLOW_IMAGES_KEY);
    if (stored === 'on' || stored === 'off') return stored === 'on';
  } catch {
    // Storage is optional; fall back to this session's choice.
  }
  return allowImagesFallback;
}
function subscribeAllowImages(listener: () => void) {
  allowImagesListeners.add(listener);
  const sync = (event: StorageEvent) => {
    if (event.key === ALLOW_IMAGES_KEY) listener();
  };
  window.addEventListener('storage', sync);
  return () => {
    allowImagesListeners.delete(listener);
    window.removeEventListener('storage', sync);
  };
}
function writeAllowImages(value: boolean) {
  allowImagesFallback = value;
  try {
    globalThis.localStorage?.setItem(ALLOW_IMAGES_KEY, value ? 'on' : 'off');
  } catch {
    // Storage is optional.
  }
  allowImagesListeners.forEach((listener) => listener());
}

// Runs whose outcome you have already seen in the conversation, so the
// minimized launcher only announces results you have not looked at yet. A
// short list, because each project keeps its own conversation.
const SEEN_RUNS_KEY = 'inspectflow:agent-seen-runs';
const MAX_SEEN_RUNS = 40;
const NO_SEEN_RUNS: readonly string[] = [];
const seenListeners = new Set<() => void>();
let seenFallback: readonly string[] = NO_SEEN_RUNS;
let seenCache: { raw: string; ids: readonly string[] } | null = null;
function readSeenRuns(): readonly string[] {
  let raw: string | null | undefined;
  try {
    raw = globalThis.localStorage?.getItem(SEEN_RUNS_KEY);
  } catch {
    // Storage is optional; fall back to this session's list.
  }
  if (typeof raw !== 'string') return seenFallback;
  // The store snapshot must stay the same object while nothing changed.
  if (seenCache?.raw !== raw) {
    let ids: readonly string[] = NO_SEEN_RUNS;
    try {
      const parsed: unknown = JSON.parse(raw);
      if (Array.isArray(parsed))
        ids = parsed.filter((item): item is string => typeof item === 'string');
    } catch {
      // A damaged list only means old results may be announced once more.
    }
    seenCache = { raw, ids };
  }
  return seenCache.ids;
}
function subscribeSeenRuns(listener: () => void) {
  seenListeners.add(listener);
  const sync = (event: StorageEvent) => {
    if (event.key === SEEN_RUNS_KEY) listener();
  };
  window.addEventListener('storage', sync);
  return () => {
    seenListeners.delete(listener);
    window.removeEventListener('storage', sync);
  };
}
function markRunSeen(runId: string) {
  const current = readSeenRuns();
  if (current.includes(runId)) return;
  const next = [...current, runId].slice(-MAX_SEEN_RUNS);
  seenFallback = next;
  try {
    globalThis.localStorage?.setItem(SEEN_RUNS_KEY, JSON.stringify(next));
  } catch {
    // Storage is optional.
  }
  seenListeners.forEach((listener) => listener());
}

// /agent/config retries after a failed request.
const CONFIG_RETRY_MS = [2000, 5000, 10000, 20000, 30000];

function errorMessage(reason: unknown) {
  return reason instanceof Error ? reason.message : '操作失敗，請重試';
}

function configErrorText(reason: unknown) {
  // fetch() itself failing means the service is not reachable at all.
  const detail =
    reason instanceof Error && !(reason instanceof TypeError)
      ? reason.message
      : '';
  return detail
    ? `讀不到 Gemini 設定：${detail}`
    : '連不上 InspectFlow 服務，讀不到 Gemini 設定；會自動重試。';
}

type ProviderProps = {
  children: ReactNode;
  project: Project | null;
};

function useController({ project }: ProviderProps) {
  const agentRun: AgentRunController = useAgentRun(project?.id ?? null);
  const [config, setConfig] = useState<AgentConfig | null>(null);
  const [loadingConfig, setLoadingConfig] = useState(true);
  const [configError, setConfigError] = useState('');
  // Each round fetches /agent/config once; failures schedule the next one.
  const [configRound, setConfigRound] = useState(0);
  const [configFailures, setConfigFailures] = useState(0);
  const [prompt, setPrompt] = useScopedState('');
  const [attachments, setAttachments] = useScopedState<Attachment[]>([]);
  const [problem, setProblem] = useScopedState('');
  const [outgoing, setOutgoing] = useState<OutgoingRequest | null>(null);
  // Image previews by run id; only this browser session has the files.
  const [sentImages, setSentImages] = useState<Record<string, SentImage[]>>({});
  const objectUrls = useRef(new Set<string>());
  const allowImages = useSyncExternalStore(
    subscribeAllowImages,
    readAllowImages,
    () => false,
  );
  const seenRuns = useSyncExternalStore(
    subscribeSeenRuns,
    readSeenRuns,
    () => NO_SEEN_RUNS,
  );
  const live = isRunActive(agentRun.run?.status);
  const busy = agentRun.starting || live;
  const configured = !!config?.configured;
  // The service answered but has no Gemini credential to use.
  const missingKey = !!config && !config.has_api_key;

  useEffect(() => {
    const controller = new AbortController();
    void api<AgentConfig>('/agent/config', 'GET', undefined, controller.signal)
      .then((next) => {
        if (controller.signal.aborted) return;
        setConfig(next);
        setConfigError('');
        setConfigFailures(0);
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted) return;
        setConfigError(configErrorText(reason));
        setConfigFailures((count) => count + 1);
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoadingConfig(false);
      });
    return () => controller.abort();
  }, [configRound]);

  // A failed request tries again with backoff instead of waiting for a reload.
  useEffect(() => {
    if (!configFailures) return;
    const delay =
      CONFIG_RETRY_MS[Math.min(configFailures, CONFIG_RETRY_MS.length) - 1];
    const timer = setTimeout(() => setConfigRound((round) => round + 1), delay);
    return () => clearTimeout(timer);
  }, [configFailures]);

  // Until Gemini is ready, coming back to this window checks again, e.g.
  // after you set the key and restarted the service.
  useEffect(() => {
    if (configured) return;
    const check = () => setConfigRound((round) => round + 1);
    window.addEventListener('focus', check);
    return () => window.removeEventListener('focus', check);
  }, [configured]);

  function retryConfig() {
    setConfigFailures(0);
    setConfigRound((round) => round + 1);
  }

  useEffect(() => {
    const urls = objectUrls.current;
    return () => {
      for (const url of urls) URL.revokeObjectURL(url);
      urls.clear();
    };
  }, []);

  function revoke(urls: string[]) {
    for (const url of urls) {
      URL.revokeObjectURL(url);
      objectUrls.current.delete(url);
    }
  }

  function uploadReferences(files: FileList | null) {
    if (!files || busy) return;
    const next = [...attachments];
    const problems: string[] = [];
    for (const file of Array.from(files)) {
      if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type)) {
        problems.push(`${file.name}：請使用 PNG、JPG 或 WebP`);
        continue;
      }
      if (file.size > 8 * 1024 * 1024) {
        problems.push(`${file.name}：圖片不得超過 8 MB`);
        continue;
      }
      if (next.length >= 4) {
        problems.push('最多可加入 4 張參考圖片');
        break;
      }
      const url = URL.createObjectURL(file);
      objectUrls.current.add(url);
      next.push({ id: crypto.randomUUID(), file, url });
    }
    setAttachments(next);
    setProblem(problems.join('；'));
  }

  function removeReference(id: string) {
    const image = attachments.find((item) => item.id === id);
    if (image) revoke([image.url]);
    setAttachments(attachments.filter((item) => item.id !== id));
  }

  // Starts a run with `text` and reference `images`. A composer request
  // passes its attachments so they come back if the run does not start.
  async function send(
    text: string,
    images: SentImage[],
    composer?: Attachment[],
  ) {
    if ((!text && !images.length) || !configured || busy) return;
    setProblem('');
    // The previous request's previews now belong to the run it started.
    const previous = agentRun.run;
    if (
      outgoing?.images.length &&
      previous &&
      previous.goal === outgoing.message &&
      !sentImages[previous.id]
    ) {
      const sent = outgoing.images;
      setSentImages((current) => ({ ...current, [previous.id]: sent }));
    }
    setOutgoing({ message: text, images });
    if (composer) {
      setPrompt('');
      setAttachments([]);
    }
    let started = false;
    try {
      started = await agentRun.start({
        message: text,
        files: images.map((image) => image.file),
        allowImages,
      });
    } catch (reason) {
      setProblem(errorMessage(reason));
    }
    if (started) return;
    // Keep the request so it can be sent again; the hook reports why.
    setOutgoing(null);
    if (composer) {
      setPrompt((current) => current || text);
      setAttachments((current) => (current.length ? current : composer));
    }
  }

  // Starts a run. Without `message` the composer is sent with its reference
  // images; suggestion chips pass their own text and send no images.
  async function generate(
    event?: SyntheticEvent<HTMLFormElement>,
    message?: string,
  ) {
    event?.preventDefault();
    if (message !== undefined) return send(message.trim(), []);
    return send(prompt.trim(), attachments.map(sentImage), attachments);
  }

  // Sends a run's request again with the same reference images. Only this
  // browser session keeps the files, so a run whose images are gone cannot
  // be repeated faithfully (see canRetry).
  async function retry(run: RunSnapshot) {
    if (!canRetry(run)) return;
    return send(run.goal.trim(), imagesFor(run) ?? []);
  }

  function canRetry(run: RunSnapshot) {
    return (imagesFor(run)?.length ?? 0) >= run.attachments;
  }

  function stop() {
    if (live && !agentRun.stopping) void agentRun.cancel();
  }

  function reset() {
    if (busy) return;
    const runIds = new Set(agentRun.runs.map((run) => run.id));
    revoke([
      ...attachments.map((item) => item.url),
      ...(outgoing?.images.map((image) => image.url) ?? []),
      ...Object.entries(sentImages)
        .filter(([id]) => runIds.has(id))
        .flatMap(([, images]) => images.map((image) => image.url)),
    ]);
    agentRun.reset();
    setPrompt('');
    setAttachments([]);
    setProblem('');
    setOutgoing(null);
    setSentImages((current) =>
      Object.fromEntries(
        Object.entries(current).filter(([id]) => !runIds.has(id)),
      ),
    );
  }

  // Reference images shown in the request bubble of a run.
  function imagesFor(run: RunSnapshot): SentImage[] | undefined {
    if (sentImages[run.id]) return sentImages[run.id];
    if (
      outgoing?.images.length &&
      run.id === agentRun.run?.id &&
      run.goal === outgoing.message
    )
      return outgoing.images;
    return undefined;
  }

  return {
    agentRun,
    config,
    loadingConfig,
    configured,
    missingKey,
    configError,
    retryConfig,
    prompt,
    setPrompt,
    attachments,
    allowImages,
    setAllowImages: writeAllowImages,
    error: problem || configError,
    busy,
    live,
    outgoing: agentRun.starting ? outgoing : null,
    imagesFor,
    uploadReferences,
    removeReference,
    generate,
    retry,
    canRetry,
    seenRuns,
    markRunSeen,
    stop,
    reset,
  };
}

export type AgentConversation = ReturnType<typeof useController>;

const ConversationContext = createContext<AgentConversation | null>(null);

function ConversationController(props: ProviderProps) {
  const controller = useController(props);
  return (
    <ConversationContext.Provider value={controller}>
      {props.children}
      <AgentOperatingLayer />
    </ConversationContext.Provider>
  );
}

export function AgentConversationProvider(props: ProviderProps) {
  return (
    <ProjectScope.Provider value={props.project?.id ?? 'none'}>
      <ConversationController {...props} />
    </ProjectScope.Provider>
  );
}

export function useAgentConversation() {
  const value = useContext(ConversationContext);
  if (!value) throw new Error('Agent conversation requires its root provider.');
  return value;
}
