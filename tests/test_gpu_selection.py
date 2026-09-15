"""GPU scheduling uses host telemetry, without allocating real GPU memory."""
import os
import subprocess
from types import SimpleNamespace

import pytest


def module():
    from backend import gpu_selection
    return gpu_selection


@pytest.fixture
def telemetry(monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    state = {
        'gpus': '0, GPU-busy, Card A, 50\n4, GPU-idle, Card B, 0\n5, GPU-active, Card C, 90\n',
        'processes': 'GPU-busy, 123\n',
    }

    def query(args, **kwargs):
        assert kwargs['timeout'] <= 10
        key = 'processes' if any('--query-compute-apps=' in arg for arg in args) else 'gpus'
        return SimpleNamespace(stdout=state[key])

    monkeypatch.setattr(subprocess, 'run', query)
    return state


def test_selects_idle_physical_gpu_instead_of_busy_gpu_zero(telemetry):
    assert module().select_idle_gpu() == {'index': 4, 'uuid': 'GPU-idle', 'name': 'Card B'}


def test_zero_utilization_with_a_compute_process_is_still_busy(telemetry):
    telemetry['processes'] += 'GPU-idle, 456\n'
    with pytest.raises(ValueError, match='沒有空閒'):
        module().select_idle_gpu()


def test_rechecks_each_time_instead_of_caching_the_first_card(telemetry):
    assert module().select_idle_gpu()['index'] == 4
    telemetry['processes'] = 'GPU-idle, 456\n'
    telemetry['gpus'] = '0, GPU-busy, Card A, 0\n4, GPU-idle, Card B, 0\n'
    assert module().select_idle_gpu()['index'] == 0


@pytest.mark.parametrize('mask', ['GPU-busy', '', '-1'])
def test_does_not_escape_configured_visibility(telemetry, monkeypatch, mask):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    with pytest.raises(ValueError, match='沒有空閒'):
        module().select_idle_gpu()


def test_uuid_visibility_is_preserved_in_worker_environment(telemetry, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-idle')
    selected = module().select_idle_gpu()
    env = module().worker_environment(selected)
    assert env['CUDA_VISIBLE_DEVICES'] == 'GPU-idle'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-idle'


def test_unknown_utilization_is_not_treated_as_idle(telemetry):
    telemetry['gpus'] = '4, GPU-idle, Card B, [N/A]\n'
    with pytest.raises(ValueError, match='沒有空閒'):
        module().select_idle_gpu()


def test_query_failure_does_not_guess_a_gpu(monkeypatch):
    def fail(*args, **kwargs):
        raise FileNotFoundError('nvidia-smi')
    monkeypatch.setattr(subprocess, 'run', fail)
    with pytest.raises(ValueError, match='無法確認'):
        module().select_idle_gpu()


def test_worker_refuses_card_claimed_after_initial_selection(telemetry):
    selected = module().select_idle_gpu()
    telemetry['processes'] += 'GPU-idle, 456\n'
    with pytest.raises(ValueError, match='已被占用'):
        module().ensure_gpu_idle(selected['uuid'])


def test_patchcore_maps_physical_uuid_to_visible_cuda_index(monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda index:
                        SimpleNamespace(uuid=['busy', 'idle'][index]))
    assert module().local_cuda_device({'uuid': 'GPU-idle'}) == 'cuda:1'


def test_numeric_mask_uses_cuda_uuid_mapping_not_host_index(telemetry, monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(uuid='idle'))
    assert module().select_idle_gpu()['index'] == 4


def test_classifier_inference_accepts_resolved_host_cuda_index(monkeypatch):
    torch = pytest.importorskip('torch')
    from backend.efficientnet import resolve_device
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 8)
    assert str(resolve_device('cuda:4')) == 'cuda:4'
