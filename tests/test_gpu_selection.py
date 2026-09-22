"""GPU scheduling uses host telemetry, without allocating real GPU memory."""
import json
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
    monkeypatch.setattr(module(), '_cuda_uuids', lambda: ['GPU-busy', 'GPU-idle'])
    assert module().local_cuda_device({'uuid': 'GPU-idle'}) == 'cuda:1'


def test_numeric_mask_uses_cuda_uuid_mapping_not_host_index(telemetry, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    monkeypatch.setattr(module(), '_cuda_uuids', lambda: ['GPU-idle'])
    assert module().select_idle_gpu()['index'] == 4


def test_uuid_lookup_does_not_initialize_cuda_in_the_api_process(monkeypatch):
    import sys
    torch = pytest.importorskip('torch')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '4,1')

    def unsafe_parent_query(*_):
        pytest.fail('GPU scheduling initialized CUDA in the long-lived API')

    monkeypatch.setattr(torch.cuda, 'get_device_properties', unsafe_parent_query)
    calls = []

    def child_query(args, **kwargs):
        calls.append((args, kwargs))
        assert args[:2] == [sys.executable, '-c']
        assert 'get_device_properties' in args[2]
        assert kwargs['check'] and kwargs['capture_output'] and kwargs['text']
        assert 0 < kwargs['timeout'] <= 10
        assert 'env' not in kwargs  # Inherit CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER.
        return SimpleNamespace(stdout=json.dumps(['GPU-first', 'GPU-second']))

    monkeypatch.setattr(subprocess, 'run', child_query)
    assert module()._cuda_uuids() == ['GPU-first', 'GPU-second']
    assert len(calls) == 1
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '4,1'


@pytest.mark.parametrize('output', [
    'not json', '{}', '[0]', '["GPU-a", "GPU-a"]', '["not-a-gpu"]',
])
def test_invalid_uuid_probe_output_never_guesses_device_order(monkeypatch, output):
    monkeypatch.setattr(subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(stdout=output))
    with pytest.raises(ValueError, match='CUDA'):
        module()._cuda_uuids()


@pytest.mark.parametrize('error', [
    subprocess.TimeoutExpired('uuid-probe', 10),
    subprocess.CalledProcessError(1, 'uuid-probe'),
    FileNotFoundError('python'),
])
def test_failed_uuid_probe_is_bounded_and_fails_closed(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(subprocess, 'run', fail)
    with pytest.raises(ValueError, match='CUDA'):
        module()._cuda_uuids()


def test_classifier_inference_accepts_resolved_host_cuda_index(monkeypatch):
    torch = pytest.importorskip('torch')
    from backend.efficientnet import resolve_device
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 8)
    assert str(resolve_device('cuda:4')) == 'cuda:4'
