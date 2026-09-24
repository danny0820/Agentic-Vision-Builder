"""Native classifier checkpoints: isolated CPU unit tests; real GPU smoke is separate."""
import importlib.util
import json

import cv2
import numpy as np
import pytest

from backend.contracts import TrainingConfig


def native():
    assert importlib.util.find_spec('backend.efficientnet') is not None, 'Native EfficientNet support is missing'
    from backend import efficientnet
    return efficientnet


def tiny_model(count):
    import torch
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.features = torch.nn.AdaptiveAvgPool2d(1)
            self.classifier = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3, count))
        def forward(self, value):
            return self.classifier(self.features(value))
    return Tiny()


def test_training_defaults_to_gpu():
    assert TrainingConfig().device == 'cuda'


def test_checkpoint_roundtrip_and_class_order(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    module = native()
    monkeypatch.setattr(module, 'build_model', tiny_model)
    model = module.build_model(2)
    path = tmp_path / 'model.pt'
    module.save_checkpoint(path, model, ['正常', 'scratch'], 64)
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint['architecture'] == 'efficientnet_v2_m'
    adapter = module.load_adapter(path, 'cpu')
    image = np.zeros((40, 96, 3), np.uint8)
    image[:, :12] = (0, 0, 255)
    result = adapter.classify(image, 64)
    assert [c['name'] for c in result['classes']] == ['正常', 'scratch']
    assert sum(c['confidence'] for c in result['classes']) == pytest.approx(1)
    with pytest.raises(ValueError, match='尺寸'):
        adapter.classify(image, 128)


def test_preprocessing_preserves_edges_and_normalizes_rgb():
    module = native()
    image = np.zeros((40, 96, 3), np.uint8)
    image[:, :12] = (0, 0, 255)
    image[:, -12:] = (255, 0, 0)
    tensor = module.image_tensor(image, 64).numpy()
    expected = cv2.cvtColor(cv2.resize(image, (64, 64)), cv2.COLOR_BGR2RGB).transpose(2, 0, 1) / 255
    expected = (expected - np.array([.485, .456, .406])[:, None, None]) / np.array([.229, .224, .225])[:, None, None]
    np.testing.assert_allclose(tensor, expected, atol=1e-6)


def test_invalid_native_checkpoint_never_falls_back(tmp_path):
    torch = pytest.importorskip('torch')
    module = native()
    path = tmp_path / 'bad.pt'
    torch.save({'architecture': 'efficientnet_v2_m', 'format_version': 99}, path)
    with pytest.raises(ValueError):
        module.read_checkpoint(path)


def test_cuda_request_fails_without_gpu(monkeypatch):
    torch = pytest.importorskip('torch')
    module = native()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(ValueError, match='CUDA'):
        module.resolve_device('cuda')


def test_native_training_selects_checkpoint_and_honors_cancellation(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    module = native()
    from backend.training_data import prepare_dataset
    from backend.training_worker import run_training
    monkeypatch.setattr(module, 'build_model', tiny_model)
    path = tmp_path / 'initial.pt'
    module.save_checkpoint(path, module.build_model(2), ['normal', 'scratch'], 64)
    samples = []
    for i in range(8):
        image = np.full((64, 64, 3), i * 25, np.uint8)
        source = tmp_path / f'{i}.png'
        cv2.imwrite(str(source), image)
        samples.append({'image_path': str(source), 'split': 'train' if i < 4 else 'validation',
                        'target': {'classification_label': ['normal', 'scratch'][i % 2]}})
    dataset = prepare_dataset('classifier', samples, tmp_path / 'dataset', {'size': 64})
    output = tmp_path / 'output'
    request = {'method': 'classifier', 'dataset': dataset, 'output_dir': str(output),
               'config': {'model_path': str(path), 'device': 'cpu', 'size': 64,
                          'epochs': 2, 'batch': 2, 'learning_rate': .001, 'patience': 1}}
    result = run_training(request)
    assert result['status'] == 'completed', result
    assert result['architecture'] == 'efficientnet_v2_m'
    assert result['selection_metric'] == 'metrics/accuracy_top1'
    assert result['selected_epoch'] in (1, 2)
    adapter = module.load_adapter(result['checkpoint_path'], 'cpu')
    assert set(adapter.names.values()) == {'normal', 'scratch'}
    (output / 'cancel').touch()
    assert run_training(request)['status'] == 'cancelled'


def test_model_accepts_official_medium_architecture_without_downloading():
    torch = pytest.importorskip('torch')
    models = pytest.importorskip('torchvision.models')
    module = native()
    with torch.device('meta'):
        reference = models.efficientnet_v2_m(weights=None, num_classes=2)
        model = module.build_model(2)
    # Strict compatibility prevents a mislabeled V2-S implementation from passing.
    model.load_state_dict(reference.state_dict(), strict=True)


def test_small_native_checkpoint_is_rejected_with_migration_guidance(tmp_path):
    torch = pytest.importorskip('torch')
    module = native()
    path = tmp_path / 'small.pt'
    module.save_checkpoint(path, tiny_model(2), ['normal', 'scratch'], 64)
    checkpoint = torch.load(path, weights_only=True)
    checkpoint['architecture'] = 'efficientnet_v2_s'
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match='V2-M'):
        module.read_checkpoint(path)


@pytest.mark.parametrize('variant', ['s', 'm'])
def test_raw_torchvision_checkpoint_requires_medium_architecture(tmp_path, variant):
    torch = pytest.importorskip('torch')
    models = pytest.importorskip('torchvision.models')
    module = native()
    path = tmp_path / 'pretrained.pth'
    # Meta tensors retain architecture shapes without allocating 200 MB of weights.
    with torch.device('meta'):
        reference = getattr(models, f'efficientnet_v2_{variant}')(weights=None)
    torch.save(reference.state_dict(), path)
    if variant == 's':
        with pytest.raises(ValueError, match='V2-M'):
            module.read_checkpoint(path)
    else:
        checkpoint = module.read_checkpoint(path)
        assert checkpoint['architecture'] == 'efficientnet_v2_m'
        assert len(checkpoint['class_names']) == 1000
        assert checkpoint['pretrained'] is True


def test_incompatible_medium_weights_report_clear_error(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    module = native()
    monkeypatch.setattr(module, 'build_model', tiny_model)
    path = tmp_path / 'broken.pt'
    module.save_checkpoint(path, tiny_model(3), ['normal', 'scratch'], 64)
    with pytest.raises(ValueError, match='V2-M'):
        module.load_adapter(path, 'cpu')


def test_public_adapter_rejects_cpu_when_gpu_is_required(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    module = native()
    monkeypatch.setattr(module, 'build_model', tiny_model)
    monkeypatch.setenv('INSPECTFLOW_REQUIRE_GPU', '1')
    path = tmp_path / 'medium.pt'
    module.save_checkpoint(path, tiny_model(2), ['normal', 'scratch'], 64)
    with pytest.raises(ValueError, match='GPU|CUDA'):
        module.load_adapter(path, 'cpu')


def test_cpu_classifier_cannot_forward_when_gpu_is_required(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    module = native()
    monkeypatch.setattr(module, 'build_model', tiny_model)
    path = tmp_path / 'medium.pt'
    module.save_checkpoint(path, tiny_model(2), ['normal', 'scratch'], 64)
    adapter = module.Classifier(module.read_checkpoint(path), 'cpu')

    def reject_forward(*args):
        raise AssertionError('CPU model forward was reached')

    adapter.model.register_forward_pre_hook(reject_forward)
    monkeypatch.setenv('INSPECTFLOW_REQUIRE_GPU', '1')
    with pytest.raises(ValueError, match='GPU|CUDA'):
        adapter.classify(np.zeros((64, 64, 3), np.uint8), 64)


def test_direct_training_rejects_cpu_when_gpu_is_required(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    module = native()
    monkeypatch.setenv('INSPECTFLOW_REQUIRE_GPU', '1')
    monkeypatch.setattr(module, 'build_model', lambda count: pytest.fail('Model initialization was reached'))
    with pytest.raises(ValueError, match='GPU|CUDA'):
        module.train({'device': 'cpu'}, {'class_names': ['normal', 'scratch']}, tmp_path,
                     {'class_names': ['normal', 'scratch']}, lambda: None, lambda *args: None)
