'use client';
import { createContext, useContext } from 'react';
import { Handle, Position, type NodeProps } from '@xyflow/react';
import { Play, Eye } from 'lucide-react';
import NodeIcon from '@/components/node-icon';
import { labels, type InspectNode } from '@/lib/inspection';
export const NodeExecutionContext = createContext<{
  run: (id: string) => void;
  show: (id: string) => void;
  shownNodeId: string | null;
  running: boolean;
  canRun: boolean;
  canRunReference: boolean;
}>({
  run: () => {},
  show: () => {},
  shownNodeId: null,
  running: false,
  canRun: false,
  canRunReference: false,
});
export default function InspectionNode({
  id,
  data,
  selected,
}: NodeProps<InspectNode>) {
  const context = useContext(NodeExecutionContext);
  const color =
    data.kind === 'dinov3'
      ? 'violet'
      : data.kind === 'threshold'
        ? 'amber'
        : 'teal';
  return (
    <div
      className={`inspection-node executable ${color} ${selected ? 'selected' : ''}`}
    >
      {!['input', 'reference'].includes(data.kind) && (
        <Handle type="target" position={Position.Left} />
      )}
      {data.kind === 'dinov3' && (
        <Handle
          id="reference"
          type="target"
          position={Position.Top}
          aria-label="正常參考圖輸入"
        />
      )}
      <div className="node-heading">
        <div className="node-symbol">
          <NodeIcon kind={data.kind} />
        </div>
        <strong>{labels[data.kind]}</strong>
      </div>
      <div className="node-actions nodrag nopan">
        <button
          disabled={
            !(data.kind === 'reference'
              ? context.canRunReference
              : context.canRun) || context.running
          }
          aria-label={`${labels[data.kind]}：執行到此`}
          onClick={(event) => {
            event.stopPropagation();
            context.run(id);
          }}
        >
          <Play size={13} />
          執行
        </button>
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
      </div>
      {data.kind !== 'result' && (
        <Handle type="source" position={Position.Right} />
      )}
    </div>
  );
}
