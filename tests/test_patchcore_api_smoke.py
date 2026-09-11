"""Opt-in genuine PatchCore lifecycle on synthetic images, not an accuracy test."""
import os
from pathlib import Path

import pytest

from test_lifecycle import workspace, good, add_samples, switch, wait_job


@pytest.mark.skipif(os.getenv('INSPECTFLOW_RUN_TRAINING_SMOKE') != '1',
                    reason='Opt-in genuine local PatchCore API smoke')
def test_real_patchcore_train_calibrate_publish_inference(workspace):
    client, _ = workspace
    weights = Path(__file__).resolve().parents[1] / 'models/wide_resnet50_2-95faca4d.pth'
    assert weights.is_file(), 'Install official PatchCore weights before opting in'
    project = good(client.post('/api/projects', json={'name': 'PatchCore real API smoke'}))
    pid = project['id']
    add_samples(pid)
    trained = wait_job(client, client.post(f'/api/projects/{pid}/train', json={
        'method': 'patchcore', 'config': {'model_path': str(weights), 'size': 64,
                                        'coreset_ratio': .25, 'device': 'cpu'},
    }), timeout=120)
    assert trained['status'] == 'completed', trained
    artifacts = good(client.get(f'/api/projects/{pid}/artifacts'))
    artifact = next(a for a in artifacts if a['id'] == trained['artifact_id'])
    assert artifact['metadata']['vector_count'] > 0
    trial = wait_job(client, client.post(f'/api/projects/{pid}/calibration-runs',
                                        json={'artifact_id': artifact['id']}))
    assert trial['status'] == 'completed', trial
    assert all(not row.get('error') for row in trial['results']), trial
    scores = [row['image_score'] for row in trial['results']]
    rules = {'threshold': (min(scores) + max(scores)) / 2,
             'pixel_threshold': max(scores) / 2, 'min_area': 1}
    good(client.post(f'/api/jobs/{trial["id"]}/calibrate', json=rules))
    version = good(client.post(f'/api/projects/{pid}/versions', json={
        'artifact_id': artifact['id'], 'name': 'real PatchCore smoke',
        'calibration_job_id': trial['id'],
    }))
    switch(client, pid, 'patchcore', 'inference')
    good(client.post(f'/api/projects/{pid}/versions/{version["id"]}/activate'))
    tested = wait_job(client, client.post(f'/api/projects/{pid}/run', json={'split': 'test'}))
    assert tested['status'] == 'completed', tested
    assert tested['version_id'] == version['id']
    report = good(client.post(f'/api/jobs/{tested["id"]}/evaluate', json=version['rules']))
    assert report['counts']['total'] == 2
    assert report['counts']['failed'] == 0
    assert report['counts']['evaluated'] == 2
    for row in tested['results']:
        assert client.get(row['heat']).status_code == 200
