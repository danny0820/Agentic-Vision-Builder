import pytest

from test_lifecycle import workspace, good


@pytest.mark.parametrize('origin', ['http://192.0.2.10:5173', 'https://192.0.2.10'])
def test_configured_network_browser_can_create_and_delete_project(workspace, monkeypatch, origin):
    client, _ = workspace
    monkeypatch.setenv('INSPECTFLOW_ALLOWED_ORIGINS', f' {origin} , http://station:5173 ')
    headers = {'Origin': origin}
    project = good(client.post('/api/projects', json={'name': 'Network browser'}, headers=headers))
    assert client.delete(f'/api/projects/{project["id"]}', headers=headers).status_code == 200
    assert client.get('/api/projects').json() == []


@pytest.mark.parametrize('origin', ['https://evil.example', 'http://192.0.2.10:9999', 'http://192.0.2.10:5173.evil.example'])
def test_unlisted_origins_cannot_write(workspace, monkeypatch, origin):
    client, _ = workspace
    monkeypatch.setenv('INSPECTFLOW_ALLOWED_ORIGINS', 'http://192.0.2.10:5173')
    response = client.post('/api/projects', json={'name': 'Blocked'}, headers={'Origin': origin})
    assert response.status_code == 403
    assert client.get('/api/projects').json() == []


def test_local_browser_still_works_with_network_configuration(workspace, monkeypatch):
    client, _ = workspace
    monkeypatch.setenv('INSPECTFLOW_ALLOWED_ORIGINS', 'http://192.0.2.10:5173')
    good(client.post('/api/projects', json={'name': 'Local'}, headers={'Origin': 'http://localhost:5173'}))


def test_network_write_requires_explicit_configuration(workspace, monkeypatch):
    client, _ = workspace
    monkeypatch.delenv('INSPECTFLOW_ALLOWED_ORIGINS', raising=False)
    response = client.post('/api/projects', json={'name': 'Blocked'}, headers={'Origin': 'http://192.0.2.10:5173'})
    assert response.status_code == 403
