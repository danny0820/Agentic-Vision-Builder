import { useState } from 'react';
import { createRoot } from 'react-dom/client';
import NodeOperationDialog from '../components/node-operation-dialog';
import {
  augmentationKinds,
  availableNodeGroups,
  insertWorkflowNode,
} from '../lib/node-library';
import { labels, type Kind } from '../lib/inspection';
import TrainingPanel from '../components/training-panel';
import { api, type Project } from '../lib/inspection';
import '../app/globals.css';

const method =
  new URL(location.href).searchParams.get('method') === 'detector'
    ? 'detector'
    : 'classifier';
const storageKey = `dataset-fixture-${method}`;
const storedId = localStorage.getItem(storageKey);
const original = storedId
  ? await api<Project>(`/projects/${storedId}`)
  : await api<Project>('/projects', 'POST', { name: '分類資料夾瀏覽器驗證' });
localStorage.setItem(storageKey, original.id);
const initial: Project = {
  ...original,
  ...original.workspaces[`${method}:train`],
  method,
  mode: 'train',
};
function Fixture() {
  const [project, setProject] = useState(initial);
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState(false);
  const [selectedAugment, setSelectedAugment] = useState<Kind | null>(null);
  const selectedNode = project.workflow.nodes.find(
    (n) => n.data.kind === selectedAugment,
  );
  const save = async () => {
    const next = await api<Project>(`/projects/${project.id}`, 'PUT', project);
    setProject(next);
    setSaved(true);
    return next;
  };
  return (
    <main style={{ padding: 24, width: 410, margin: '0 auto' }}>
      <h1>{method === 'detector' ? 'YOLO 偵測' : '影像分類'} · 訓練資料</h1>
      <TrainingPanel
        project={project}
        selectedKind="train_input"
        artifacts={[]}
        job={null}
        disabled={busy}
        prepare={save}
        onConfig={(training) => {
          setProject({ ...project, training });
          setSaved(false);
        }}
        onProject={setProject}
        onJob={() => {}}
        onRefresh={async () => {}}
        onImages={() => {}}
        onUpload={() => {}}
        onCalibrationUpload={() => {}}
        onCalibrationFolder={() => {}}
        onInference={() => {}}
        onBusyChange={setBusy}
      />
      <button
        onClick={() => {
          if (!project.workflow.nodes.some((node) => node.data.kind === 'crop'))
            setProject({
              ...project,
              workflow: insertWorkflowNode(project.workflow, 'crop', 'crop'),
            });
          setSelectedAugment('crop');
        }}
      >
        設定 ROI
      </button>
      <section aria-label="資料擴增節點">
        {availableNodeGroups(method, 'train', project.workflow)
          .flatMap((group) => group.kinds)
          .filter((kind) => augmentationKinds.has(kind))
          .map((kind) => (
            <button
              key={kind}
              onClick={() => {
                setProject({
                  ...project,
                  workflow: insertWorkflowNode(project.workflow, kind, kind),
                });
                setSelectedAugment(kind);
              }}
            >
              加入{labels[kind]}
            </button>
          ))}
        {selectedNode && (
          <NodeOperationDialog
            key={selectedNode.id}
            node={selectedNode}
            project={project}
            selectedImage=""
            disabled={busy}
            uploadProgress=""
            onUpload={() => {}}
            onFolder={() => {}}
            onRemove={() => {}}
            onRemoveAll={() => {}}
            onApply={async ({ data }) => {
              setProject({
                ...project,
                workflow: {
                  ...project.workflow,
                  nodes: project.workflow.nodes.map((n) =>
                    n.id === selectedNode.id
                      ? { ...n, data: { ...n.data, ...data } }
                      : n,
                  ),
                },
              });
            }}
          />
        )}
      </section>
      <button disabled={busy} onClick={() => void save()}>
        保存流程
      </button>
      {saved && <output>流程已保存</output>}
    </main>
  );
}
createRoot(document.getElementById('root')!).render(<Fixture />);
