"""Scheduling failures must happen before a training job is queued."""
import json
from pathlib import Path

import pytest

from test_lifecycle import workspace, good, add_samples, switch, wait_job, api, lifecycle
from test_gpu_selection import telemetry


def project(client, tmp_path, method='detector'):
    pid = good(client.post('/api/projects', json={'name': 'GPU scheduling'}))['id']
    add_samples(pid, supervised_data=method != 'patchcore')
    weights = tmp_path / 'initial.pt'
    weights.write_bytes(b'configuration test only')
    switch(client, pid, method, 'train', training={'model_path': str(weights)})
    return pid


@pytest.mark.parametrize('method', ['patchcore', 'classifier', 'detector'])
def test_all_busy_rejected_before_queue(workspace, tmp_path, telemetry, method):
    client, _ = workspace
    pid = project(client, tmp_path, method)
    telemetry['processes'] += 'GPU-idle, 456\n'
    response = client.post(f'/api/projects/{pid}/train', json={'method': method})
    assert response.status_code == 422
    assert '沒有空閒' in response.text
    assert good(client.get(f'/api/projects/{pid}'))['jobs'] == []


def test_selected_worker_config_and_environment_are_pinned_without_changing_draft(workspace, tmp_path, telemetry, monkeypatch):
    client, _ = workspace
    pid = project(client, tmp_path)
    from backend import processes
    from backend import gpu_selection
    monkeypatch.setattr(gpu_selection, '_cuda_uuids', lambda: ['GPU-busy', 'GPU-idle'])
    monkeypatch.setattr(processes, 'capture_identity', lambda pid: {'pid': pid})
    monkeypatch.setattr(processes, 'terminate_popen', lambda _: None)

    class Worker:
        pid = 12345

        def __init__(self, args, **kwargs):
            request = json.loads(Path(args[-1]).read_text())
            assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == 'GPU-idle'
            assert request['config']['device'] == '0'
            assert request['gpu']['index'] == 4
            assert request['gpu']['uuid'] == 'GPU-idle'
            output = Path(request['output_dir'])
            output.mkdir()
            checkpoint = output / 'model.pt'
            checkpoint.write_bytes(b'fake completed checkpoint for dispatch test')
            (output / 'result.json').write_text(json.dumps({
                'status': 'completed', 'checkpoint_path': str(checkpoint)}))

        def poll(self):
            return 0

        def wait(self, **_):
            return 0

    monkeypatch.setattr(lifecycle.subprocess, 'Popen', Worker)
    job = wait_job(client, client.post(f'/api/projects/{pid}/train', json={'method': 'detector'}))
    assert job['gpu']['index'] == 4
    assert job['status'] == 'completed', job
    assert job['config']['device'] == 'cuda:1'
    artifact = good(client.get(f'/api/projects/{pid}/artifacts'))[0]
    assert artifact['config']['device'] == 'cuda:1'
    assert job['snapshot']['training']['device'] == 'cuda'


def test_cpu_does_not_query_gpu(workspace, tmp_path, monkeypatch):
    client, _ = workspace
    pid = project(client, tmp_path)
    from backend import gpu_selection
    def unexpected():
        pytest.fail('CPU work queried NVIDIA telemetry')
    monkeypatch.setattr(gpu_selection, 'select_idle_gpu', unexpected)
    def stop(jid, samples):
        job = api.get_job(jid)
        assert job['config']['device'] == 'cpu'
        job.update(status='cancelled')
        api.put_job(job)
    monkeypatch.setattr(lifecycle, 'execute_training', stop)
    result = wait_job(client, client.post(f'/api/projects/{pid}/train', json={
        'method': 'detector', 'config': {'device': 'cpu'}}))
    assert result['status'] == 'cancelled'


def test_gpu_only_workstation_rejects_cpu_before_queue(workspace, tmp_path, monkeypatch):
    client, _ = workspace
    pid = project(client, tmp_path)
    monkeypatch.setenv('INSPECTFLOW_REQUIRE_GPU', '1')
    response = client.post(f'/api/projects/{pid}/train', json={
        'method': 'detector', 'config': {'device': 'cpu'}})
    assert response.status_code == 422
    assert '限定 GPU' in response.json()['detail']
    assert good(client.get(f'/api/projects/{pid}'))['jobs'] == []


def test_gpu_only_workstation_pins_cuda_without_idle_desktop_requirement(workspace, tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.setenv('INSPECTFLOW_REQUIRE_GPU', '1')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    client, _ = workspace
    pid = project(client, tmp_path)
    def stop(jid, samples):
        job = api.get_job(jid)
        assert job['config']['device'] == 'cuda:0'
        job.update(status='cancelled')
        api.put_job(job)
    monkeypatch.setattr(lifecycle, 'execute_training', stop)
    result = wait_job(client, client.post(f'/api/projects/{pid}/train', json={'method': 'detector'}))
    assert result['status'] == 'cancelled'


def test_imported_model_records_runtime_gpu_instead_of_stale_training_cpu(workspace, tmp_path, monkeypatch):
    from test_lifecycle import imported_detector
    torch = pytest.importorskip('torch')
    monkeypatch.setenv('INSPECTFLOW_REQUIRE_GPU', '1')
    monkeypatch.setenv('INSPECTFLOW_INFERENCE_DEVICE', 'cuda:0')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'Imported GPU model'}))['id']
    add_samples(pid)
    switch(client, pid, 'detector', 'train', training={'device': 'cpu'})
    client, pid, artifact, _ = imported_detector(workspace, tmp_path, monkeypatch, pid=pid)
    assert artifact['config']['device'] == 'cuda:0'


@pytest.mark.parametrize(('mps', 'expected'), [(False, 'cpu'), (True, 'mps')])
def test_patchcore_auto_keeps_non_cuda_fallback(workspace, tmp_path, monkeypatch, mps, expected):
    torch = pytest.importorskip('torch')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: mps)
    client, _ = workspace
    pid = project(client, tmp_path, 'patchcore')
    from backend import gpu_selection
    def unexpected():
        pytest.fail('Non-CUDA auto work queried NVIDIA telemetry')
    monkeypatch.setattr(gpu_selection, 'select_idle_gpu', unexpected)
    def stop(jid, samples):
        job = api.get_job(jid)
        job.update(status='cancelled')
        api.put_job(job)
    monkeypatch.setattr(lifecycle, 'execute_training', stop)
    result = wait_job(client, client.post(f'/api/projects/{pid}/train', json={
        'method': 'patchcore', 'config': {'device': 'auto'}}))
    assert result['snapshot']['training']['device'] == expected
