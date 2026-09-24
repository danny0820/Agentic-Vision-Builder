"""A GPU-only workstation must never silently run model work on the CPU."""
import pytest

from backend import gpu_selection


@pytest.fixture
def cuda(monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.delenv('INSPECTFLOW_REQUIRE_GPU', raising=False)
    monkeypatch.delenv('INSPECTFLOW_INFERENCE_DEVICE', raising=False)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    return torch.cuda


def test_default_inference_uses_visible_cuda_device(cuda):
    assert gpu_selection.inference_device() == 'cuda:0'


def test_missing_cuda_fails_instead_of_falling_back(cuda, monkeypatch):
    monkeypatch.setattr(cuda, 'is_available', lambda: False)
    with pytest.raises(ValueError, match='CUDA'):
        gpu_selection.inference_device()


@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_gpu_only_policy_rejects_non_cuda_execution(cuda, monkeypatch, device):
    monkeypatch.setenv('INSPECTFLOW_REQUIRE_GPU', '1')
    with pytest.raises(ValueError, match='GPU'):
        gpu_selection.inference_device(device)


def test_explicit_cpu_remains_available_without_workstation_policy(cuda):
    assert gpu_selection.inference_device('cpu') == 'cpu'


def test_invisible_gpu_is_rejected(cuda):
    with pytest.raises(ValueError, match='不可見'):
        gpu_selection.inference_device('cuda:1')


@pytest.mark.parametrize('device', ['auto', 'cuda', '0', 'cuda:0'])
def test_gpu_aliases_resolve_without_cpu_fallback(cuda, device):
    assert gpu_selection.inference_device(device) == 'cuda:0'
