"""Algorithm/artifact checks; synthetic data do not establish inspection accuracy."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from backend import patchcore


def test_squared_l2_known_distances_and_chunk_boundaries():
    queries = np.array([[0, 0], [3, 4], [9, 2], [3, 4]], np.float32)
    bank = np.array([[0, 0], [10, 2], [3, 0], [3, 0]], np.float32)
    expected = ((queries[:, None].astype(np.float64) - bank[None]) ** 2).sum(axis=2)
    for query_chunk, bank_chunk in [(1, 1), (3, 2), (100, 100)]:
        scores, indices = patchcore.nearest_squared_l2(queries, bank,
                                                     query_chunk=query_chunk, bank_chunk=bank_chunk)
        np.testing.assert_array_equal(scores, expected.min(axis=1))
        np.testing.assert_array_equal(indices, expected.argmin(axis=1))
    assert scores.tolist() == [0, 16, 1, 16]


def test_coreset_deterministic_unique_and_preserves_original_vectors(tmp_path):
    features = np.arange(20 * 160, dtype=np.float32).reshape(20, 160) / 100
    selected = patchcore.approximate_greedy_coreset(features, 6, seed=7, directory=tmp_path)
    again = patchcore.approximate_greedy_coreset(features, 6, seed=7, directory=tmp_path)
    np.testing.assert_array_equal(selected, again)
    assert len(np.unique(selected)) == 6
    assert selected.min() >= 0 and selected.max() < len(features)
    assert features[selected].shape == (6, 160)
    duplicate_indices = patchcore.approximate_greedy_coreset(np.ones((12, 4), np.float32), 9)
    assert len(np.unique(duplicate_indices)) == 9
    assert list(tmp_path.iterdir()) == []


def test_coreset_cancellation_cleans_disk_projection(tmp_path):
    calls = 0

    def cancelled():
        nonlocal calls
        calls += 1
        return calls > 3

    with pytest.raises(patchcore.Cancelled):
        patchcore.approximate_greedy_coreset(np.arange(400, dtype=np.float32).reshape(100, 4),
                                           50, directory=tmp_path, cancelled=cancelled)
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def fake_extractor(monkeypatch, tmp_path):
    # A deterministic feature fixture; never installed as a runtime fallback.
    weights = tmp_path / 'test.weights'
    weights.write_bytes(b'test-only-model')

    class Extractor:
        signature = hashlib.sha256(weights.read_bytes()).hexdigest()

        def features(self, image, size):
            values = image.reshape(-1)[:4].astype(np.float32)
            return np.repeat(values[:, None], patchcore.EMBEDDING_DIM, axis=1), (2, 2)

    monkeypatch.setattr(patchcore, '_get_extractor', lambda config: Extractor())
    return {'model_path': str(weights), 'size': 32, 'coreset_ratio': 0.5, 'seed': 4}


def test_fit_save_reload_provenance_and_predict(tmp_path, fake_extractor):
    images = [np.full((10, 12, 3), value, dtype=np.uint8) for value in (10, 30)]
    destination = tmp_path / 'bank'
    progress = []
    metadata = patchcore.fit(iter(images), destination, fake_extractor, progress=progress.append)
    assert metadata['vector_count'] == 4
    assert metadata['original_vector_count'] == 8
    assert metadata['image_count'] == 2
    assert metadata['patches_per_image'] == 4
    assert patchcore.validate_bank(destination, fake_extractor) == metadata
    indices = np.load(destination / 'coreset_indices.npy', allow_pickle=False)
    bank = np.load(destination / 'memory_bank.npy', allow_pickle=False)
    raw = np.repeat(np.array([10] * 4 + [30] * 4)[:, None], 1024, axis=1)
    np.testing.assert_array_equal(bank, raw[indices])
    assert progress[-1]['stage'] == 'completed'
    assert sorted(path.name for path in destination.iterdir()) == ['coreset_indices.npy', 'manifest.json', 'memory_bank.npy']
    sample = np.full((7, 13, 3), 15, np.uint8)
    anomaly_map, image_score = patchcore.predict(sample, destination, fake_extractor)
    assert anomaly_map.shape == sample.shape[:2]
    assert anomaly_map.dtype == np.float32
    assert image_score == 25 * 1024
    np.testing.assert_allclose(anomaly_map, image_score, rtol=1e-6)
    with pytest.raises(ValueError, match='已有產物'):
        patchcore.fit(images, destination, fake_extractor)


@pytest.mark.parametrize('change', ['size', 'weights', 'bank', 'indices', 'score_method'])
def test_bank_rejects_changed_recipe_or_corruption(tmp_path, fake_extractor, change):
    destination = tmp_path / 'bank'
    patchcore.fit([np.full((10, 10, 3), 4, np.uint8)], destination, fake_extractor)
    check = dict(fake_extractor)
    if change == 'size':
        check['size'] = 64
    elif change == 'weights':
        import os
        weight = Path(fake_extractor['model_path'])
        stat = weight.stat()
        weight.write_bytes(b'bad!-only-model')
        os.utime(weight, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    elif change == 'score_method':
        path = destination / 'manifest.json'
        manifest = json.loads(path.read_text())
        manifest['score_method'] = 'unknown'
        path.write_text(json.dumps(manifest))
    else:
        path = destination / ('memory_bank.npy' if change == 'bank' else 'coreset_indices.npy')
        with path.open('r+b') as handle:
            handle.seek(-1, 2)
            handle.write(b'\xff')
    with pytest.raises(patchcore.NotReady):
        patchcore.validate_bank(destination, check)


def test_bank_budget_is_explicit_and_cancelled_fit_not_published(tmp_path, fake_extractor):
    images = [np.ones((10, 10, 3), np.uint8)] * 3
    with pytest.raises(ValueError, match='上限'):
        patchcore.fit(images, tmp_path / 'limited', {**fake_extractor, 'max_vectors': 1})
    assert list((tmp_path / 'limited').iterdir()) == []
    with pytest.raises(ValueError, match='暫存需求'):
        patchcore.fit(images, tmp_path / 'disk', {**fake_extractor, 'max_temp_bytes': 20})
    assert list((tmp_path / 'disk').iterdir()) == []
    with pytest.raises(patchcore.Cancelled):
        patchcore.fit(images, tmp_path / 'cancelled', fake_extractor, cancelled=lambda: True)
    assert not (tmp_path / 'cancelled' / 'manifest.json').exists()


def test_patch_score_max_is_distinct_from_smoothed_map():
    raw = np.array([0, 0, 0, 16], np.float32)
    heatmap = patchcore.score_map(raw, (2, 2), 32, (13, 19))
    assert heatmap.shape == (13, 19)
    assert float(heatmap.max()) < float(raw.max())
    assert float(raw.max()) == 16


def test_missing_weights_reports_unavailable_without_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv('PATCHCORE_MODEL_PATH', raising=False)
    assert patchcore.status()['configured'] is False
    with pytest.raises(patchcore.NotReady, match='PATCHCORE_MODEL_PATH'):
        patchcore.model_signature()
    with pytest.raises(patchcore.NotReady):
        patchcore.fit([np.zeros((32, 32, 3), np.uint8)], tmp_path, {})
    assert list(tmp_path.iterdir()) == []


def test_model_status_does_not_report_replaced_loaded_weights(monkeypatch, tmp_path):
    from types import SimpleNamespace
    path = tmp_path / 'weights.pth'
    path.write_bytes(b'previous checkpoint')
    monkeypatch.setenv('PATCHCORE_MODEL_PATH', str(path))
    monkeypatch.setattr(patchcore, '_extractor', SimpleNamespace(
        path=path, signature=patchcore.model_signature(str(path))))
    assert patchcore.status()['loaded']
    path.write_bytes(b'changed checkpoint!')
    assert not patchcore.status()['loaded']


def test_model_verification_rejects_wrong_architecture(tmp_path):
    torch = pytest.importorskip('torch')
    pytest.importorskip('torchvision')
    path = tmp_path / 'wrong.pt'
    torch.save({'wrong_architecture': torch.ones(1)}, path)
    with pytest.raises(patchcore.NotReady, match='WideResNet50-2'):
        patchcore.verify_model({'model_path': str(path), 'device': 'cpu'})


def test_aggregation_matches_reference_patch_order():
    torch = pytest.importorskip('torch')
    functional = torch.nn.functional
    layer2 = torch.arange(2 * 4 * 4, dtype=torch.float32).reshape(1, 2, 4, 4)
    layer3 = torch.arange(3 * 2 * 2, dtype=torch.float32).reshape(1, 3, 2, 2)
    expected_layers = []
    # Direct loops independently check zero-padding, interpolation and patch order.
    for layer in (layer2, layer3):
        padded = functional.pad(layer, (1, 1, 1, 1))
        rows = []
        for y in range(layer.shape[-2]):
            for x in range(layer.shape[-1]):
                rows.append(padded[0, :, y:y + 3, x:x + 3].flatten())
        patches = torch.stack(rows).reshape(layer.shape[-2], layer.shape[-1], -1)
        spatial = patches.permute(2, 0, 1).unsqueeze(0)
        spatial = functional.interpolate(spatial, (4, 4), mode='bilinear', align_corners=False)
        flattened = spatial[0].permute(1, 2, 0).reshape(16, 1, -1)
        expected_layers.append(functional.adaptive_avg_pool1d(flattened, 1024).squeeze(1))
    expected = functional.adaptive_avg_pool1d(torch.stack(expected_layers, 1).reshape(16, 1, -1), 1024).squeeze(1)
    actual = patchcore.aggregate_features(layer2, layer3)
    assert actual.shape == (16, 1024)
    torch.testing.assert_close(actual, expected)
