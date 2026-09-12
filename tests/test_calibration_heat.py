"""Calibration heat images use one observed scale without repeating inference."""
import copy

import cv2
import numpy as np
import pytest

from test_lifecycle import api, lifecycle, numerical_patchcore, patchcore, wait_job, workspace


def decoded(response):
    assert response.status_code == 200, response.text
    return cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)


def test_calibration_heat_preserves_gradient_and_shared_batch_scale(numerical_patchcore, monkeypatch):
    state = numerical_patchcore()

    def gradient(image, directory, config):
        maximum = 6. if image.mean() < 100 else 10.
        score = np.tile(np.linspace(3, maximum, image.shape[1], dtype=np.float32), (image.shape[0], 1))
        return score, maximum

    monkeypatch.setattr(patchcore, 'predict', gradient)
    job = wait_job(state.client, state.client.post(f'/api/projects/{state.pid}/calibration-runs',
                   json={'artifact_id': state.artifact['id']}))
    assert job['status'] == 'completed'
    assert not any(row.get('error') for row in job['results'])
    original_job = copy.deepcopy(job)

    def no_inference(*args, **kwargs):
        raise AssertionError('Viewing calibration heat must reuse saved scores')

    monkeypatch.setattr(patchcore, 'predict', no_inference)
    images = []
    for row in job['results']:
        response = state.client.get(row['heat'])
        actual = decoded(response)
        score = np.load(state.runtime / state.pid / job['id'] / f'{row["image_id"]}.npy', allow_pickle=False)
        expected = cv2.applyColorMap((score / 10. * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        assert len(np.unique(actual.reshape(-1, 3), axis=0)) > 1
        np.testing.assert_array_equal(actual, expected)
        assert response.headers['cache-control'] == 'no-store'
        cropped = decoded(state.client.get(row['crop']))
        preview = decoded(state.client.get(f'/api/jobs/{job["id"]}/preview/{row["image_id"]}',
                          params={'threshold': 20, 'pixel_threshold': 20, 'min_area': 1}))
        np.testing.assert_array_equal(preview, cv2.addWeighted(cropped, .6, expected, .4, 0))
        images.append(actual)
    np.testing.assert_array_equal(images[0][:, 0], images[1][:, 0])
    assert api.get_job(job['id']) == original_job


def test_zero_score_calibration_heat_and_preview_remain_valid(numerical_patchcore, monkeypatch):
    state = numerical_patchcore()
    monkeypatch.setattr(patchcore, 'predict', lambda image, *_:
                        (np.zeros(image.shape[:2], np.float32), 0.))
    job = wait_job(state.client, state.client.post(f'/api/projects/{state.pid}/calibration-runs',
                   json={'artifact_id': state.artifact['id']}))
    assert job['status'] == 'completed'
    row = job['results'][0]
    heat = decoded(state.client.get(row['heat']))
    expected = cv2.applyColorMap(np.zeros(heat.shape[:2], np.uint8), cv2.COLORMAP_TURBO)
    np.testing.assert_array_equal(heat, expected)
    preview = decoded(state.client.get(f'/api/jobs/{job["id"]}/preview/{row["image_id"]}',
                      params={'threshold': 0, 'pixel_threshold': 0, 'min_area': 1}))
    assert preview.shape == heat.shape


def test_version_inference_heat_keeps_frozen_scale(numerical_patchcore):
    state = numerical_patchcore()
    job = wait_job(state.client, state.client.post(f'/api/projects/{state.pid}/run', json={'split': 'test'}))
    assert job['status'] == 'completed'
    for row in job['results']:
        score = np.load(state.runtime / state.pid / job['id'] / f'{row["image_id"]}.npy', allow_pickle=False)
        expected = cv2.applyColorMap((np.clip(score / state.version['heat_max'], 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        np.testing.assert_array_equal(decoded(state.client.get(row['heat'])), expected)


@pytest.mark.parametrize('results, expected', [
    ([], 1e-12),
    ([{'max_score': 0.}], 1e-12),
    ([{'error': 'failed', 'max_score': 1000.}], 1e-12),
    ([{'max_score': float('nan')}, {'max_score': float('inf')},
      {'max_score': None}, {}, {'max_score': -1.}, {'max_score': 4.},
      {'error': 'failed', 'max_score': 1000.}], 4.),
])
def test_calibration_heat_scale_ignores_missing_failed_and_nonfinite_scores(results, expected):
    assert lifecycle.calibration_heat_max({'results': results}) == expected
