'use client';
/* eslint-disable next/no-img-element -- Execution previews are exact local backend outputs. */
import { useEffect, useState } from 'react';
import {
  ReactFlow,
  ReactFlowProvider,
  Background,
  useReactFlow,
  type Node,
  type NodeProps,
} from '@xyflow/react';
import { Check, Expand } from 'lucide-react';
import InspectionNode, {
  NodeExecutionContext,
} from '@/components/inspection-node';
import ExecutionEdge from '@/components/execution-edge';
import JobActivity from '@/components/job-activity';
import StudioButton from '@/components/studio-button';
import {
  labels,
  type Flow,
  type Job,
  type InspectNode,
  type Project,
} from '@/lib/inspection';
import './workflow-monitor.css';

type MonitorNode = Node<InspectNode['data'] & { status: string }, 'inspection'>;
function MonitorStep(props: NodeProps<MonitorNode>) {
  const { data } = props;
  return (
    <div className={`monitor-step ${data.status}`}>
      <InspectionNode {...props} />
      <small>
        {data.status === 'running' ? (
          '執行中'
        ) : data.status === 'completed' ? (
          <>
            <Check size={13} />
            已完成
          </>
        ) : data.status === 'failed' ? (
          '此步驟失敗'
        ) : data.status === 'cancelled' ? (
          '已取消'
        ) : (
          '待執行'
        )}
      </small>
    </div>
  );
}
const nodeTypes = { inspection: MonitorStep };
const edgeTypes = { execution: ExecutionEdge };

function Monitor({
  project,
  flow,
  job,
  onAdvanced,
  onResults,
}: {
  project: Project;
  flow: Flow;
  job: Job | null;
  onAdvanced: () => void;
  onResults: () => void;
}) {
  const relevant =
    job?.project_id === project.id && job.method === project.method
      ? job
      : null;
  const active = !!relevant && ['queued', 'running'].includes(relevant.status);
  const shown = relevant?.snapshot.workflow ?? flow;
  const executingNodeId =
    relevant?.status === 'running' &&
    relevant.current_node_id &&
    relevant.node_states?.[relevant.current_node_id] === 'running'
      ? relevant.current_node_id
      : null;
  const executingEdgeIds = new Set(
    shown.edges
      .filter((edge) => edge.target === executingNodeId)
      .map((edge) => edge.id),
  );
  const [selected, setSelected] = useState<string | null>(null);
  const [follow, setFollow] = useState(true);
  const focused = follow && active ? executingNodeId : selected;
  const { fitView } = useReactFlow();
  useEffect(() => {
    if (!follow || !active || !focused) return;
    void fitView({
      nodes: [{ id: focused }],
      padding: 0.65,
      maxZoom: 0.9,
      duration: 300,
    });
  }, [active, fitView, focused, follow]);
  const chosen = shown.nodes.find((node) => node.id === focused);
  const currentImageId = relevant?.current_image_id;
  const outputs = (relevant?.node_outputs ?? []).filter(
    (item) => !currentImageId || item.image_id === currentImageId,
  );
  const output = (
    focused
      ? outputs.filter((item) => item.id === focused && item.url)
      : outputs.filter((item) => item.url)
  ).at(-1);
  const result = relevant?.results
    .filter((item) => !currentImageId || item.image_id === currentImageId)
    .at(-1);
  const image = project.images.find(
    (item) => item.id === relevant?.current_image_id,
  );
  const preview = output?.url
    ? {
        url: output.url,
        alt: `${labels[output.kind]}的影像輸出`,
        caption: `處理步驟輸出 · ${labels[output.kind]}`,
      }
    : !focused && result?.overlay
      ? {
          url: result.overlay,
          alt: `工作結果疊圖 · ${result.name}`,
          caption: `結果疊圖 · ${result.name}`,
        }
      : image?.url
        ? {
            url: image.url,
            alt: `來源影像 · ${image.name}${chosen ? ' · 此步驟尚無影像輸出' : ''}`,
            caption: chosen ? '來源影像 · 此步驟尚無影像輸出' : '來源影像',
          }
        : null;
  // Lay out the same edges compactly for observation; saved canvas positions stay untouched.
  const ordered = [...shown.nodes].sort(
    (a, b) => a.position.x - b.position.x || a.position.y - b.position.y,
  );
  const nodes: MonitorNode[] = ordered.map((node, index) => {
    const state = relevant?.node_states?.[node.id] ?? 'idle';
    return {
      id: node.id,
      type: 'inspection',
      position: { x: (index % 2) * 245, y: Math.floor(index / 2) * 110 },
      selected: node.id === focused,
      data: {
        ...node.data,
        status:
          state === 'running' && node.id !== executingNodeId ? 'idle' : state,
      },
    };
  });
  return (
    <section className="workflow-monitor panel" aria-label="流程執行視圖">
      <header>
        <div>
          <h2>流程執行視圖</h2>
          <p>
            {relevant
              ? `${relevant.kind === 'training' ? '訓練' : relevant.kind === 'calibration' ? '校準' : '檢測'}工作 · ${relevant.status === 'completed' ? '最近一次完成紀錄' : relevant.status === 'queued' ? '等待執行的流程' : relevant.status === 'running' ? '正在執行的流程' : '最近工作紀錄'}`
              : '目前流程 · 點選步驟查看說明，執行時自動顯示進度'}
          </p>
        </div>
        <StudioButton className="secondary" onClick={onAdvanced}>
          進階編輯
        </StudioButton>
      </header>
      <div className="monitor-controls">
        <label>
          <input
            type="checkbox"
            checked={follow}
            onChange={(event) => setFollow(event.target.checked)}
          />
          自動跟隨執行步驟
        </label>
        <StudioButton
          className="secondary"
          onClick={() => {
            setFollow(false);
            setSelected(null);
            void fitView({ padding: 0.15, maxZoom: 0.85, duration: 250 });
          }}
        >
          <Expand size={14} />
          完整流程
        </StudioButton>
      </div>
      <div className={`monitor-body${preview ? ' has-preview' : ''}`}>
        <div className="monitor-canvas">
          <NodeExecutionContext.Provider
            value={{
              run: () => {},
              show: () => {},
              shownNodeId: focused,
              running: active,
              executingNodeId,
              executingEdgeIds,
              canRun: false,
              canRunReference: false,
              mode: relevant?.snapshot.mode ?? project.mode,
              readOnly: true,
            }}
          >
            <ReactFlow<MonitorNode>
              key={
                relevant?.id ??
                `${project.id}:${project.method}:${project.mode}`
              }
              nodes={nodes}
              edges={shown.edges.map((edge) => ({
                ...edge,
                type: 'execution',
                animated: false,
              }))}
              nodeTypes={nodeTypes}
              edgeTypes={edgeTypes}
              nodesDraggable={false}
              nodesConnectable={false}
              edgesReconnectable={false}
              deleteKeyCode={null}
              onNodeClick={(_, node) => {
                setFollow(false);
                setSelected(node.id);
              }}
              fitView
              fitViewOptions={{ padding: 0.08, maxZoom: 0.95 }}
              minZoom={0.12}
              maxZoom={1.3}
              proOptions={{ hideAttribution: true }}
            >
              <Background gap={22} />
            </ReactFlow>
          </NodeExecutionContext.Provider>
        </div>
        {preview && (
          <figure>
            <img src={preview.url} alt={preview.alt} />
            <figcaption>{preview.caption}</figcaption>
          </figure>
        )}
      </div>
      <footer>
        {relevant ? (
          <JobActivity job={relevant} />
        ) : (
          <p>尚未開始。由右側準備資料，或請 Agent 協助規劃。</p>
        )}
        {chosen && (
          <p>
            {labels[chosen.data.kind]}
            {output
              ? ` · ${output.shape.join(' × ')} · ${output.ms.toFixed(1)} ms`
              : ' · 尚無此步驟的影像輸出'}
          </p>
        )}
        {active && !preview && (
          <p>訓練進度來自實際工作；影像輸出會在處理步驟完成後出現。</p>
        )}
        {relevant && (
          <StudioButton className="secondary" onClick={onResults}>
            查看本次工作與結果
          </StudioButton>
        )}
      </footer>
    </section>
  );
}

export default function WorkflowMonitor(props: Parameters<typeof Monitor>[0]) {
  return (
    <ReactFlowProvider>
      <Monitor {...props} />
    </ReactFlowProvider>
  );
}
