"""Training failure contracts and opt-in real one-epoch smoke, not accuracy tests."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend import supervised
from backend.training_data import prepare_dataset
from backend.training_worker import atomic_json, numeric_metrics, run_training


@pytest.fixture(autouse=True)
def isolated_adapter_device(monkeypatch):
    if os.getenv('INSPECTFLOW_RUN_TRAINING_SMOKE') != '1':
        monkeypatch.setenv('INSPECTFLOW_INFERENCE_DEVICE', 'cpu')
        monkeypatch.delenv('INSPECTFLOW_REQUIRE_GPU', raising=False)


def test_missing_local_weights_fail_without_successful_artifact(tmp_path):
    result = run_training({'method': 'classifier', 'config': {'model_path': 'missing.pt'}, 'output_dir': str(tmp_path)})
    assert result['status'] == 'failed'
    assert '本機 .pt' in result['error']
    assert 'checkpoint_path' not in result
    assert json.loads((tmp_path / 'result.json').read_text(encoding='utf-8')) == result


def test_precancelled_worker_never_starts_training(tmp_path):
    (tmp_path / 'cancel').touch()
    result = run_training({'method': 'detector', 'config': {}, 'output_dir': str(tmp_path)})
    assert result['status'] == 'cancelled'
    assert not (tmp_path / 'selected.pt').exists()


def test_metrics_cannot_write_nonfinite_progress(tmp_path):
    metrics = numeric_metrics({'loss': np.float32(.5), 'nan': float('nan'), 'inf': float('inf'), 'name': 'x'})
    assert metrics == {'loss': .5}
    atomic_json(tmp_path / 'progress.json', metrics)
    assert json.loads((tmp_path / 'progress.json').read_text()) == metrics
    assert not (tmp_path / 'progress.json.tmp').exists()


def test_version_checkpoint_cache_tracks_file_contents(tmp_path, monkeypatch):
    monkeypatch.setattr(supervised, 'MODELS', {})
    loaded = []

    def fake_model(path):
        loaded.append(path)
        return SimpleNamespace(task='detect', names={0: 'scratch'})

    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=fake_model))
    first, second = tmp_path / 'first.pt', tmp_path / 'second.pt'
    first.write_bytes(b'one')
    second.write_bytes(b'two')
    one = supervised.load_model('detector', first)
    assert supervised.load_model('detector', first) is one
    two = supervised.load_model('detector', second)
    assert one is not two and len(loaded) == 2
    previous_stat = first.stat()
    first.write_bytes(b'new')
    os.utime(first, ns=(previous_stat.st_atime_ns, previous_stat.st_mtime_ns))
    assert supervised.load_model('detector', first) is not one
    assert len(loaded) == 3


def test_version_classifier_preserves_roi_edges_and_rgb_order(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    captured = []

    class Model:
        def predict(self, **kwargs):
            captured.append(kwargs['source'])
            return [SimpleNamespace(names={0: '正常', 1: 'scratch'}, probs=SimpleNamespace(data=torch.tensor([.7, .3])))]

    monkeypatch.setattr(supervised, 'load_model', lambda *args: Model())
    image = np.zeros((40, 96, 3), np.uint8)
    image[:, :12] = (0, 0, 255)
    image[:, -12:] = (255, 0, 0)
    result = supervised.predict('classifier', image, 64, tmp_path / 'version.pt')
    assert result['classes'][0]['name'] == '正常'
    array = captured[0].numpy()
    np.testing.assert_array_equal(array[0, :, 32, 0], [1, 0, 0])
    np.testing.assert_array_equal(array[0, :, 32, -1], [0, 0, 1])
    expected = cv2.cvtColor(cv2.resize(image, (64, 64)), cv2.COLOR_BGR2RGB).transpose(2, 0, 1) / 255
    np.testing.assert_allclose(array[0], expected, atol=1e-7)


def test_detector_forwards_version_nms_iou(monkeypatch):
    captured = []

    def predict(**kwargs):
        captured.append(kwargs)
        return [SimpleNamespace(boxes=[])]

    monkeypatch.setattr(supervised, 'load_model', lambda *args: SimpleNamespace(predict=predict))
    assert supervised.predict('detector', np.zeros((64, 64, 3), np.uint8), 64, iou=.45) == {'detections': []}
    assert captured[0]['iou'] == .45


@pytest.mark.skipif(os.getenv('INSPECTFLOW_RUN_TRAINING_SMOKE') != '1', reason='Opt-in real local training smoke')
@pytest.mark.parametrize('method', ['classifier', 'detector'])
def test_real_one_epoch_training_and_saved_checkpoint_inference(tmp_path, method):
    pytest.importorskip('ultralytics')
    root = Path(__file__).resolve().parents[1]
    weights = root / 'models' / ('efficientnet_v2_m-dc08266a.pth' if method == 'classifier' else 'yolo26n.pt')
    if not weights.is_file():
        pytest.skip('Trusted local EfficientNet/YOLO26 smoke weights are not installed')
    rng = np.random.default_rng(17)
    samples = []
    for index in range(12):
        image = rng.integers(0, 50, (64, 112, 3), dtype=np.uint8)
        class_id = index % 2
        image[12:48, 24:72] = (0, 230, 60) if class_id else (210, 30, 0)
        source = tmp_path / f'image-{index}.png'
        cv2.imwrite(str(source), image)
        samples.append({
            'image_path': str(source), 'split': 'train' if index < 8 else 'validation',
            'target': {'classification_label': ['normal', 'scratch'][class_id],
                           'label': 'unknown', 'detection_reviewed': True,
                           'boxes': [{'x': 24 / 112, 'y': 12 / 64, 'w': 48 / 112, 'h': 36 / 64,
                                      'label': ['normal', 'scratch'][class_id]}]},
        })
    dataset = prepare_dataset(method, samples, tmp_path / 'dataset', {'size': 64})
    output = tmp_path / 'output'
    request = {'method': method, 'dataset': dataset, 'output_dir': str(output),
               'config': {'model_path': str(weights), 'size': 64, 'epochs': 1, 'batch': 4,
                          'learning_rate': .001, 'patience': 2, 'seed': 17, 'device': os.getenv('INSPECTFLOW_SMOKE_DEVICE', 'cpu')}}
    request_path = tmp_path / 'request.json'
    atomic_json(request_path, request)
    environment = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
    worker = [str(root / 'tests' / 'training_forward_audit.py')] if method == 'detector' else ['-m', 'backend.training_worker']
    process = subprocess.run([sys.executable, *worker, '--request', str(request_path)],
                             cwd=root, env=environment, capture_output=True, text=True, encoding='utf-8', timeout=240)
    assert process.returncode == 0, process.stdout[-6000:] + process.stderr[-6000:]
    if method == 'detector':
        devices = json.loads(request_path.with_name('forward_devices.json').read_text())
        assert devices['construction'], 'The detector stride-construction forward was not audited'
        assert devices['execution'], 'The detector training forwards were not audited'
    result = json.loads((output / 'result.json').read_text(encoding='utf-8'))
    assert result['status'] == 'completed'
    assert result['selected_epoch'] == 1
    assert result['class_names'] == ['normal', 'scratch']
    assert result['selection_metric'] in result['metrics']
    assert len(result['checkpoint_sha256']) == 64
    prediction = supervised.predict(method, cv2.imread(samples[-1]['image_path']), 64, result['checkpoint_path'],
                                    device=request['config']['device'])
    assert ('classes' if method == 'classifier' else 'detections') in prediction
    if method == 'classifier':
        assert {entry['name'] for entry in prediction['classes']} == {'normal', 'scratch'}
