// Shared, render-safe state for Agent operation overlays (operating bar,
// ghost cursor, spotlight, canvas diff badges). Written by the run hook,
// read by overlays and canvases.

import { create } from 'zustand';
import type { AgentChange } from '@/lib/agent-bridge';
import type { RunSnapshot } from '@/lib/agent-run';

export type SpotlightMode = 'act' | 'handoff' | 'show';

export type AgentSpotlight = {
  anchor: string;
  mode: SpotlightMode;
  label?: string;
  stepId?: string;
  // Handoff only: lets the user skip the requested action.
  canSkip?: boolean;
  // Handoff only: the run belongs to another project than the one open, so
  // the callout explains that (in `label`) instead of pointing at a button.
  blocked?: boolean;
};

export type AgentCursor = {
  x: number;
  y: number;
  visible: boolean;
  clicking: boolean;
  label?: string;
};

export type AgentRunControls = {
  pause: () => Promise<void>;
  resume: () => Promise<void>;
  cancel: () => Promise<void>;
  // Rejects when the skip could not be reported.
  skipHandoff: (stepId: string) => Promise<void>;
};

type ChangeRecord = AgentChange & { at: number };

type AgentUiState = {
  // The run currently operating the workstation (null when idle).
  activeRun: RunSnapshot | null;
  controls: AgentRunControls | null;
  // Follow mode: navigate to the page the Agent operates on.
  follow: boolean;
  spotlight: AgentSpotlight | null;
  cursor: AgentCursor;
  // Client step currently executing; user input inside it means "take over".
  executing: { stepId: string; anchor: string | null } | null;
  changes: Record<string, ChangeRecord>;
  setActiveRun: (run: RunSnapshot | null) => void;
  setControls: (controls: AgentRunControls | null) => void;
  setFollow: (follow: boolean) => void;
  setSpotlight: (spotlight: AgentSpotlight | null) => void;
  setCursor: (cursor: Partial<AgentCursor>) => void;
  setExecuting: (
    executing: { stepId: string; anchor: string | null } | null,
  ) => void;
  markChange: (change: AgentChange) => void;
  clearChange: (scope: AgentChange['scope'], id: string) => void;
  clearChanges: (scope?: AgentChange['scope']) => void;
};

const FOLLOW_KEY = 'inspectflow:agent-follow';

function initialFollow() {
  try {
    return globalThis.localStorage?.getItem(FOLLOW_KEY) !== 'off';
  } catch {
    return true;
  }
}

export const useAgentUi = create<AgentUiState>((set) => ({
  activeRun: null,
  controls: null,
  follow: initialFollow(),
  spotlight: null,
  cursor: { x: 0, y: 0, visible: false, clicking: false },
  executing: null,
  changes: {},
  setActiveRun: (activeRun) => set({ activeRun }),
  setControls: (controls) => set({ controls }),
  setFollow: (follow) => {
    try {
      globalThis.localStorage?.setItem(FOLLOW_KEY, follow ? 'on' : 'off');
    } catch {
      // Storage is optional.
    }
    set({ follow });
  },
  setSpotlight: (spotlight) => set({ spotlight }),
  setCursor: (cursor) =>
    set((state) => ({ cursor: { ...state.cursor, ...cursor } })),
  setExecuting: (executing) => set({ executing }),
  markChange: (change) =>
    set((state) => ({
      changes: {
        ...state.changes,
        [`${change.scope}:${change.id}`]: { ...change, at: Date.now() },
      },
    })),
  clearChange: (scope, id) =>
    set((state) => {
      const key = `${scope}:${id}`;
      if (!(key in state.changes)) return state;
      const changes = { ...state.changes };
      delete changes[key];
      return { changes };
    }),
  clearChanges: (scope) =>
    set((state) => ({
      changes: scope
        ? Object.fromEntries(
            Object.entries(state.changes).filter(
              ([, change]) => change.scope !== scope,
            ),
          )
        : {},
    })),
}));

// Convenience selector for canvases: the latest change for one node.
export function useAgentChange(
  scope: AgentChange['scope'],
  id: string,
): ChangeRecord | undefined {
  return useAgentUi((state) => state.changes[`${scope}:${id}`]);
}
