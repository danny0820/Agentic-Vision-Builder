'use client';

import { useEffect, useRef, useState } from 'react';
import { api } from '@/lib/inspection';
import type {
  AgentActionProposal,
  AgentCapabilities,
  AgentTask,
} from '@/lib/agent';

const active = (task: AgentTask) =>
  task.status === 'pending' || task.status === 'running';
const errorText = (error: unknown) =>
  error instanceof Error ? error.message : '無法取得任務狀態';

export function useAgentTasks(projectId: string | null) {
  const [state, setState] = useState<{
    projectId: string | null;
    tasks: AgentTask[];
  }>({ projectId, tasks: [] });
  const [error, setError] = useState('');
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [submitting, setSubmitting] = useState<string | null>(null);
  const [capabilities, setCapabilities] = useState<AgentCapabilities | null>(
    null,
  );
  const scope = useRef(projectId);
  const controllers = useRef(new Set<AbortController>());
  const submitLock = useRef(false);
  const cancellationLocks = useRef(new Set<string>());
  const keys = useRef(new Map<string, string>());
  const tasks = state.projectId === projectId ? state.tasks : [];

  if (state.projectId !== projectId) {
    setState({ projectId, tasks: [] });
    setError('');
    setErrors({});
    setSubmitting(null);
  }
  function remember(task: AgentTask) {
    if (scope.current !== projectId || task.project_id !== projectId) return;
    setState((current) => ({
      projectId,
      tasks: [
        task,
        ...(current.projectId === projectId ? current.tasks : []).filter(
          (item) => item.id !== task.id,
        ),
      ],
    }));
  }

  useEffect(() => {
    const controller = new AbortController();
    void api<AgentCapabilities>(
      '/agent/capabilities',
      'GET',
      undefined,
      controller.signal,
    )
      .then(setCapabilities)
      .catch(() => {});
    return () => controller.abort();
  }, []);

  useEffect(() => {
    scope.current = projectId;
    submitLock.current = false;
    if (!projectId) return;
    const controller = new AbortController();
    controllers.current.add(controller);
    void api<AgentTask[]>(
      `/projects/${projectId}/agent/tasks`,
      'GET',
      undefined,
      controller.signal,
    )
      .then((items) => {
        if (!controller.signal.aborted)
          setState({
            projectId,
            tasks: items.filter((item) => item.project_id === projectId),
          });
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(errorText(reason));
      });
    const pendingControllers = controllers.current;
    return () => {
      for (const pending of pendingControllers) pending.abort();
      pendingControllers.clear();
    };
  }, [projectId]);

  const activeIds = tasks
    .filter(active)
    .map((task) => task.id)
    .sort()
    .join(',');
  useEffect(() => {
    if (!projectId || !activeIds) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const updates = await Promise.all(
          activeIds
            .split(',')
            .map((id) =>
              api<AgentTask>(
                `/agent/tasks/${id}`,
                'GET',
                undefined,
                controller.signal,
              ),
            ),
        );
        if (!controller.signal.aborted) {
          setState((current) => ({
            projectId,
            tasks: current.tasks.map(
              (task) =>
                updates.find(
                  (item) =>
                    item.id === task.id && item.project_id === projectId,
                ) ?? task,
            ),
          }));
          setError('');
        }
      } catch (reason) {
        if (!controller.signal.aborted) setError(errorText(reason));
      }
      if (!controller.signal.aborted)
        timer = setTimeout(() => void poll(), 1000);
    }
    timer = setTimeout(() => void poll(), 1000);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [projectId, activeIds]);

  async function reload() {
    if (!projectId) return;
    const controller = new AbortController();
    controllers.current.add(controller);
    try {
      const items = await api<AgentTask[]>(
        `/projects/${projectId}/agent/tasks`,
        'GET',
        undefined,
        controller.signal,
      );
      if (!controller.signal.aborted && scope.current === projectId) {
        setState({
          projectId,
          tasks: items.filter((task) => task.project_id === projectId),
        });
        setError('');
      }
    } catch (reason) {
      if (!controller.signal.aborted && scope.current === projectId)
        setError(errorText(reason));
    } finally {
      controllers.current.delete(controller);
    }
  }
  async function submit(proposal: AgentActionProposal) {
    if (!projectId || proposal.project_id !== projectId || submitLock.current)
      return;
    submitLock.current = true;
    setSubmitting(proposal.proposal_id);
    setErrors((current) => ({ ...current, [proposal.proposal_id]: '' }));
    const controller = new AbortController();
    controllers.current.add(controller);
    const storageKey = `inspectflow:agent-task:${projectId}:${proposal.proposal_id}`;
    let key = keys.current.get(storageKey);
    try {
      key ??= localStorage.getItem(storageKey) ?? undefined;
    } catch {
      /* In-memory key still protects retries when storage is unavailable. */
    }
    key ??= crypto.randomUUID();
    keys.current.set(storageKey, key);
    try {
      localStorage.setItem(storageKey, key);
    } catch {
      /* Private storage can be unavailable. */
    }
    try {
      // Reconcile before any retry. The same proposal always retains the same key.
      const records = await api<AgentTask[]>(
        `/projects/${projectId}/agent/tasks`,
        'GET',
        undefined,
        controller.signal,
      );
      const existing = records.find(
        (task) => task.proposal_id === proposal.proposal_id,
      );
      if (existing) {
        remember(existing);
        return;
      }
      const task = await api<AgentTask>(
        `/projects/${projectId}/agent/tasks`,
        'POST',
        { proposal_id: proposal.proposal_id, idempotency_key: key },
        controller.signal,
      );
      remember(task);
    } catch (reason) {
      if (!controller.signal.aborted && scope.current === projectId)
        setErrors((current) => ({
          ...current,
          [proposal.proposal_id]: `${errorText(reason)}。再次提交前會先核對既有任務。`,
        }));
    } finally {
      controllers.current.delete(controller);
      if (scope.current === projectId) {
        submitLock.current = false;
        setSubmitting(null);
      }
    }
  }

  async function cancel(task: AgentTask) {
    if (
      task.project_id !== projectId ||
      !active(task) ||
      cancellationLocks.current.has(task.id)
    )
      return;
    cancellationLocks.current.add(task.id);
    const controller = new AbortController();
    controllers.current.add(controller);
    try {
      remember(
        await api<AgentTask>(
          `/agent/tasks/${task.id}/cancel`,
          'POST',
          undefined,
          controller.signal,
        ),
      );
    } catch (reason) {
      if (!controller.signal.aborted && scope.current === projectId)
        setError(errorText(reason));
    } finally {
      cancellationLocks.current.delete(task.id);
      controllers.current.delete(controller);
    }
  }
  return {
    tasks,
    error,
    errors,
    submitting,
    submit,
    cancel,
    reload,
    capabilities,
    setCapabilities,
  };
}
