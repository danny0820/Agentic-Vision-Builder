"""Actual per-node outputs and observable progress, including non-image resources."""
import threading
import time

import cv2
import numpy as np
import pytest

from test_lifecycle import numerical_patchcore, workspace, good, wait_job, api, patchcore
from test_lifecycle import switch, add_samples









def assert_image(client, output, expected_shape=None):
    response = client.get(output['url'])
    assert response.status_code == 200
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert list(image.shape[:2]) == output['shape']
    if expected_shape:
        assert image.shape[:2] == expected_shape
    return image


def test_training_saves_actual_input_crop_and_preprocess(numerical_patchcore):
    state = numerical_patchcore()
    job = state.training
    assert job['started_at'] <= job['finished_at'] <= job['updated_at']
    assert len(job['node_outputs']) == 6
    stages = [n for n in job['snapshot']['workflow']['nodes']
              if n['data']['kind'] == 'train_patchcore']
    assert len(stages) == 1
    assert job['node_states'][stages[0]['id']] == 'completed'
    for image_id in [row['id'] for row in job['sources']]:
        outputs = {o['kind']: o for o in job['node_outputs'] if o['image_id'] == image_id}
        original = assert_image(state.client, outputs['train_input'], (64, 96))
        cropped = assert_image(state.client, outputs['crop'], (48, 72))
        processed = assert_image(state.client, outputs['preprocess'], (64, 64))
        np.testing.assert_array_equal(cropped, original[8:56, 12:84])
        np.testing.assert_array_equal(processed, cv2.resize(cropped, (64, 64)))
    for node in job['snapshot']['workflow']['nodes']:
        if node['data']['kind'] in ('validation','publish'):
            assert node['id'] not in job['node_states']
        else:
            assert job['node_states'][node['id']] == 'completed'


def test_training_completion_is_consistent_before_followup_save(numerical_patchcore, monkeypatch):
    published = []
    original = api.put_job

    def observe_final_save(job):
        if job.get('kind') == 'training' and job['status'] == 'completed':
            # The artifact publication transaction has already committed, so
            # polling clients can see this row before the ordinary final save.
            stored = api.get_job(job['id'])
            with api.db() as connection:
                artifact = connection.execute(
                    'SELECT id FROM artifacts WHERE id=?', (stored['artifact_id'],)).fetchone()
            published.append((stored, artifact is not None))
        return original(job)

    monkeypatch.setattr(api, 'put_job', observe_final_save)
    state = numerical_patchcore()
    assert len(published) == 1
    stored, has_artifact = published[0]
    assert stored['id'] == state.training['id']
    assert stored['status'] == 'completed' and has_artifact
    assert stored['started_at'] <= stored['finished_at'] <= stored['updated_at']


def test_full_inference_and_calibration_keep_all_outputs(numerical_patchcore):
    state = numerical_patchcore()
    tested = wait_job(state.client, state.client.post(f'/api/projects/{state.pid}/run', json={'split':'test'}))
    for job in (state.calibration, tested):
        assert len(job['node_outputs']) == 14
        for result in job['results']:
            outputs = {o['kind']:o for o in job['node_outputs'] if o['image_id']==result['image_id']}
            assert set(outputs) == {'input','crop','preprocess','memory_bank','patchcore','threshold','result'}
            bank = outputs.pop('memory_bank')
            assert bank['payload']['artifact_id'] == state.artifact['id']
            assert 'url' not in bank and bank['shape'] == []
            index = job['node_outputs'].index(bank)
            assert state.client.get(f'/api/jobs/{job["id"]}/nodes/{index}').status_code == 404
            for output in outputs.values():
                assert_image(state.client, output)
            assert outputs['patchcore']['payload']['image_score'] == result['image_score']
            assert outputs['result']['payload']['decision'] == result['decision']


def test_slow_model_reports_active_node_and_keeps_upstream_output(numerical_patchcore, monkeypatch):
    state = numerical_patchcore()
    entered, release = threading.Event(), threading.Event()
    original = patchcore.predict

    def slow(*args, **kwargs):
        entered.set()
        assert release.wait(20)
        return original(*args, **kwargs)

    monkeypatch.setattr(patchcore, 'predict', slow)
    job = good(state.client.post(f'/api/projects/{state.pid}/run', json={'split':'test'}))
    try:
        assert entered.wait(10)
        running = good(state.client.get(f'/api/jobs/{job["id"]}'))
        assert running['status'] == 'running'
        assert running['current_node_kind'] == 'patchcore'
        assert running['node_states'][running['current_node_id']] == 'running'
        assert running['current_image_name']
        assert {o['kind'] for o in running['node_outputs']} == {'input','crop','preprocess','memory_bank'}
        assert_image(state.client, next(o for o in running['node_outputs'] if o['kind']=='crop'))
    finally:
        release.set()
        api.pool.submit(lambda: None).result(timeout=30)
    finished = good(state.client.get(f'/api/jobs/{job["id"]}'))
    assert finished['status'] == 'completed'
    assert finished['current_node_id'] is None
    assert 'running' not in finished['node_states'].values()


def test_failed_model_marks_failed_node_without_fabricated_image(numerical_patchcore, monkeypatch):
    state = numerical_patchcore()
    def fail(*args, **kwargs):
        raise ValueError('explicit model failure')
    monkeypatch.setattr(patchcore, 'predict', fail)
    job = wait_job(state.client, state.client.post(f'/api/projects/{state.pid}/run', json={'split':'test'}))
    model_node = next(n['id'] for n in job['snapshot']['workflow']['nodes'] if n['data']['kind']=='patchcore')
    assert job['node_states'][model_node] == 'failed'
    assert all(r['error']=='explicit model failure' for r in job['results'])
    assert not any(o['kind'] in ('patchcore','threshold','result') for o in job['node_outputs'])


def test_calibration_and_training_restore_after_many_preview_jobs(numerical_patchcore):
    state = numerical_patchcore()
    for index in range(25):
        api.put_job({'id': f'preview-{index}', 'project_id': state.pid,
                     'kind': 'inference', 'method': 'patchcore', 'status': 'completed',
                     'created': time.time(), 'results': [], 'node_outputs': []})
    restored = good(state.client.get(f'/api/projects/{state.pid}'))
    jobs = {job['id']: job for job in restored['jobs']}
    assert state.training['id'] in jobs
    assert jobs[state.calibration['id']]['calibration']['artifact_id'] == state.artifact['id']
    assert 'preview-0' not in jobs  # Ordinary preview history stays bounded.
