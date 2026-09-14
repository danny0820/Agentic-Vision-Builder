import { useState } from 'react';
import { createRoot } from 'react-dom/client';
import TrainingPanel from '../components/training-panel';
import { api, type Project } from '../lib/inspection';
import '../app/globals.css';

const storedId = localStorage.getItem('classification-fixture-project');
const original = storedId
  ? await api<Project>(`/projects/${storedId}`)
  : await api<Project>('/projects', 'POST', { name: '分類資料夾瀏覽器驗證' });
localStorage.setItem('classification-fixture-project', original.id);
const initial: Project = {
  ...original,
  ...original.workspaces['classifier:train'],
  method: 'classifier',
  mode: 'train',
};
function Fixture() {
  const [project, setProject] = useState(initial);
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState(false);
  const save = async () => {
    const next = await api<Project>(`/projects/${project.id}`, 'PUT', project);
    setProject(next);
    setSaved(true);
    return next;
  };
  return (
    <main style={{ padding: 24, width: 410, margin: '0 auto' }}>
      <h1>影像分類 · 訓練資料</h1>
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
        onArtifact={() => {}}
        onRefresh={async () => {}}
        onImages={() => {}}
        onUpload={() => {}}
        onCalibrationUpload={() => {}}
        onCalibrationFolder={() => {}}
        onInference={() => {}}
        onBusyChange={setBusy}
      />
      <button disabled={busy} onClick={() => void save()}>
        保存流程
      </button>
      {saved && <output>流程已保存</output>}
    </main>
  );
}
createRoot(document.getElementById('root')!).render(<Fixture />);
