'use client';
import { createContext, useContext, useState } from 'react';
import { Handle, Position, type NodeProps } from '@xyflow/react';
import { Play, Eye, ChevronDown, Plus, Minus, ScanLine } from 'lucide-react';
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '@/components/ui/collapsible';
import { labels, type InspectNode, type NodeOutput } from '@/lib/inspection';
export const NodeExecutionContext = createContext<{
  run: (id: string) => void;
  running: boolean;
  outputs: NodeOutput[];
  stale: boolean;
  canRun: boolean;
  upload: () => void;
  uploadFolder: () => void;
  uploadProgress: string;
}>({
  run: () => {},
  running: false,
  outputs: [],
  stale: false,
  canRun: false,
  upload: () => {},
  uploadFolder: () => {},
  uploadProgress: '',
});
export default function InspectionNode({
  id,
  data,
  selected,
}: NodeProps<InspectNode>) {
  const context = useContext(NodeExecutionContext);
  const [open, setOpen] = useState(false);
  const [zoom, setZoom] = useState(1);
  const output = context.outputs.find((o) => o.id === id);
  const [wasSelected, setWasSelected] = useState(selected);
  if (selected !== wasSelected) {
    setWasSelected(selected);
    if (selected) setOpen(true);
  }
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
      {data.kind !== 'input' && (
        <Handle type="target" position={Position.Left} />
      )}
      <div className="node-heading">
        <div className="node-symbol">
          <ScanLine size={17} />
        </div>
        <div>
          <strong>{labels[data.kind]}</strong>
        </div>
      </div>
      <Collapsible
        open={open}
        onOpenChange={setOpen}
        className="nodrag nopan nowheel"
      >
        {data.kind === 'input' && (
          <div className="node-actions">
            <button disabled={context.running} onClick={context.upload}>
              上傳圖片
            </button>
            <button disabled={context.running} onClick={context.uploadFolder}>
              上傳資料夾
            </button>
          </div>
        )}
        {data.kind === 'input' && context.uploadProgress && (
          <output>{context.uploadProgress}</output>
        )}
        <div className="node-actions">
          <button
            disabled={!context.canRun || context.running}
            aria-label={`${labels[data.kind]}：執行到此`}
            onClick={() => {
              setOpen(true);
              context.run(id);
            }}
          >
            <Play size={13} />
            執行到此
          </button>
          <CollapsibleTrigger aria-label={`${labels[data.kind]}：顯示輸出`}>
            <Eye size={13} />
            {open ? '收合輸出' : '顯示輸出'}
            <ChevronDown size={12} />
          </CollapsibleTrigger>
        </div>
        <CollapsibleContent>
          <div className="node-output">
            {output ? (
              <>
                <p className={context.stale ? 'stale-output' : ''}>
                  {context.stale
                    ? '設定或試跑圖片已變更 · 此為舊輸出'
                    : `${output.shape[1]} × ${output.shape[0]} · ${output.ms} ms`}
                </p>
                <div className="zoom-controls">
                  <button
                    aria-label="縮小節點輸出"
                    onClick={() => setZoom((z) => Math.max(0.5, z - 0.25))}
                  >
                    <Minus size={13} />
                  </button>
                  <span>{Math.round(zoom * 100)}%</span>
                  <button
                    aria-label="放大節點輸出"
                    onClick={() => setZoom((z) => Math.min(4, z + 0.25))}
                  >
                    <Plus size={13} />
                  </button>
                  <button onClick={() => setZoom(1)}>適合寬度</button>
                </div>
                <div className="node-output-scroll">
                  <img
                    src={output.url}
                    alt={`${labels[output.kind]}實際輸出`}
                    draggable={false}
                    style={{ width: `${zoom * 100}%`, maxWidth: 'none' }}
                  />
                </div>
                <Collapsible>
                  <CollapsibleTrigger className="payload-toggle">
                    顯示／收合數值資料
                  </CollapsibleTrigger>
                  <CollapsibleContent>
                    <pre>{JSON.stringify(output.payload, null, 2)}</pre>
                  </CollapsibleContent>
                </Collapsible>
              </>
            ) : (
              <p>
                {context.running
                  ? '執行中，等待此節點完成…'
                  : '尚無輸出。先選擇圖片，再按「執行到此」。'}
              </p>
            )}
          </div>
        </CollapsibleContent>
      </Collapsible>
      {data.kind !== 'result' && (
        <Handle type="source" position={Position.Right} />
      )}
    </div>
  );
}
