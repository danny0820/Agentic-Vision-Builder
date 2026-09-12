import pytest

from test_lifecycle import workspace, good, add_samples, api, lifecycle


def test_delete_project_hides_owned_data_and_preserves_other_project(workspace):
    client, _ = workspace
    project = good(client.post('/api/projects', json={'name': 'Delete me'}))
    pid = project['id']
    add_samples(pid)
    image = good(client.get(f'/api/projects/{pid}'))['images'][0]
    other = good(client.post('/api/projects', json={'name': 'Keep me'}))
    api.put_job({'id': 'old-job', 'project_id': pid, 'status': 'completed'})
    lifecycle.save_record('versions', pid, {'id': 'old-version'})
    lifecycle.save_record('artifacts', pid, {'id': 'old-artifact'})
    assert client.delete(f'/api/projects/{pid}').status_code == 200
    assert [item['id'] for item in good(client.get('/api/projects'))] == [other['id']]
    for path in [f'/api/projects/{pid}', image['url'], '/api/jobs/old-job',
                 f'/api/projects/{pid}/versions', f'/api/projects/{pid}/artifacts']:
        assert client.get(path).status_code == 404, path
    assert client.put(f'/api/projects/{pid}', json=project).status_code == 404
    assert client.post(f'/api/projects/{pid}/versions/old-version/activate').status_code == 404
    assert good(client.get(f'/api/projects/{other["id"]}'))['name'] == 'Keep me'
    assert client.delete(f'/api/projects/{other["id"]}').status_code == 200
    assert good(client.get('/api/projects')) == []
    assert client.delete('/api/projects/missing').status_code == 404


@pytest.mark.parametrize('status', ['queued', 'running'])
def test_delete_project_waits_for_its_active_jobs(workspace, status):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'Busy'}))['id']
    other = good(client.post('/api/projects', json={'name': 'Idle'}))['id']
    job = {'id': 'busy', 'project_id': pid, 'status': status}
    api.put_job(job)
    assert client.delete(f'/api/projects/{pid}').status_code == 409
    assert client.get(f'/api/projects/{pid}').status_code == 200
    assert client.delete(f'/api/projects/{other}').status_code == 200
    job['status'] = 'cancelled'
    api.put_job(job)
    assert client.delete(f'/api/projects/{pid}').status_code == 200
