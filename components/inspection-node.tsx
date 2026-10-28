'use client';
import { createContext, useContext, useEffect, useId, useState } from 'react';
import { Handle, Position, type NodeProps } from '@xyflow/react';
import { Play, Eye } from 'lucide-react';
import NodeIcon from '@/components/node-icon';
import { labels, nodeContracts, type InspectNode } from '@/lib/inspection';
import NodeHelp from '@/components/node-help';
import { augmentationKinds } from '@/lib/node-library';
import { trainingNodeAction, nodeHasVisualOutput } from '@/lib/training-flow';
import type { AgentChange } from '@/lib/agent-bridge';
import { useAgentChange } from '@/lib/agent-ui-store';

// Agent edits glow on the node with a short diff badge, then fade out.
const AGENT_CHANGE_MS = 6000;
const agentChangeText: Record<AgentChange['kind'], string> = {
  added: '新增',
  changed: '已調整',
  removed: '移除',
  targeted: '',
};

function useRecentAgentChange(id: string) {
  const change = useAgentChange('flow', id);
  const [expiredAt, setExpiredAt] = useState(0);
  useEffect(() => {
    if (!change) return;
    const timer = window.setTimeout(
      () => setExpiredAt(change.at),
      Math.max(0, change.at + AGENT_CHANGE_MS - Date.now()),
    );
    return () => window.clearTimeout(timer);
  }, [change]);
  return change && change.at !== expiredAt ? change : null;
}
export const NodeExecutionContext = createContext<{
  run: (id: string) => void;
  show: (id: string) => void;
  shownNodeId: string | null;
  running: boolean;
  executingNodeId: string | null;
  executingEdgeIds: ReadonlySet<string>;
  canRun: boolean;
  canRunReference: boolean;
  mode: 'train' | 'inference';
  readOnly?: boolean;
}>({
  run: () => {},
  show: () => {},
  shownNodeId: null,
  running: false,
  executingNodeId: null,
  executingEdgeIds: new Set(),
  canRun: false,
  canRunReference: false,
  mode: 'inference',
});
export default function InspectionNode({
  id,
  data,
  selected,
}: NodeProps<InspectNode>) {
  const context = useContext(NodeExecutionContext);
  const descriptionId = useId();
  const executing = context.executingNodeId === id;
  const agentChange = useRecentAgentChange(id);
  const agentLabel = agentChange
    ? agentChange.label || agentChangeText[agentChange.kind]
    : '';
  const trainingAction =
    context.mode === 'train' ? trainingNodeAction(data.kind) : null;
  const runLabel =
    trainingAction === 'train'
      ? data.kind === 'train_classifier' || data.kind === 'train_detector'
        ? '訓練'
        : '建庫'
      : trainingAction === 'calibrate'
        ? '校準'
        : trainingAction === 'publish'
          ? '保存'
          : '執行';
  return (
    <NodeHelp kind={data.kind}>
      <div
        className={`inspection-node executable ${selected ? 'selected' : ''}`}
        data-executing={executing}
        data-agent-state={agentChange?.kind}
        aria-busy={executing}
      >
        {agentChange && (
          <span
            key={agentChange.at}
            className="agent-op-node-glow"
            aria-hidden
          />
        )}
        {agentChange && agentLabel && (
          <span
            key={`diff-${agentChange.at}`}
            className="agent-op-diff"
            data-kind={agentChange.kind}
            title={agentLabel}
          >
            <span className="sr-only">Agent：</span>
            {agentLabel}
          </span>
        )}
        {!['input', 'reference', 'train_input'].includes(data.kind) &&
          !(data.kind === 'memory_bank' && context.mode === 'inference') && (
            <Handle type="target" position={Position.Left} />
          )}
        {data.kind === 'patchcore' && (
          <Handle
            id="memory"
            type="target"
            position={Position.Top}
            aria-label="Memory Bank 輸入"
          />
        )}
        <button
          type="button"
          className="node-heading node-help-trigger nodrag"
          aria-describedby={descriptionId}
          aria-label={`${labels[data.kind]}：功能說明`}
        >
          <div className="node-symbol">
            <NodeIcon kind={data.kind} />
          </div>
          <strong>{labels[data.kind]}</strong>
        </button>
        <span id={descriptionId} className="sr-only">
          {nodeContracts[data.kind].description} 輸入：
          {nodeContracts[data.kind].input}。輸出：
          {nodeContracts[data.kind].output}。
        </span>
        {!context.readOnly && (
          <div className="node-actions nodrag nopan">
            {!augmentationKinds.has(data.kind) && (
              <>
                <button
                  disabled={
                    (!trainingAction &&
                      !(data.kind === 'reference'
                        ? context.canRunReference
                        : context.canRun)) ||
                    context.running
                  }
                  aria-label={`${labels[data.kind]}：${trainingAction ? runLabel : '執行到此'}`}
                  title={
                    data.kind === 'train_patchcore'
                      ? '執行完整特徵提取、Coreset 抽樣與 Memory Bank 建庫'
                      : undefined
                  }
                  onClick={(event) => {
                    event.stopPropagation();
                    context.run(id);
                  }}
                >
                  <Play size={13} />
                  {runLabel}
                </button>
                {nodeHasVisualOutput(data.kind, context.mode) && (
                  <button
                    aria-label={`${labels[data.kind]}：${context.shownNodeId === id ? '收合' : '顯示'}輸出`}
                    aria-expanded={context.shownNodeId === id}
                    onClick={(event) => {
                      event.stopPropagation();
                      context.show(id);
                    }}
                  >
                    <Eye size={13} />
                    {context.shownNodeId === id ? '收合' : '顯示'}
                  </button>
                )}
              </>
            )}
          </div>
        )}
        {!['result', 'publish'].includes(data.kind) && (
          <Handle type="source" position={Position.Right} />
        )}
      </div>
    </NodeHelp>
  );
}
