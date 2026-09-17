import io
import csv
import zipfile

from PIL import Image

from test_lifecycle import workspace, good, api


def test_label_workspace_is_independent_of_projects_and_jobs(workspace):
    client, _ = workspace
    assert good(client.get('/api/projects')) == []
    dataset = good(client.post('/api/labels/datasets', json={
        'name': 'Independent labels', 'mode': 'binary',
    }))
    assert good(client.get('/api/projects')) == []
    project = good(client.post('/api/projects', json={'name': 'Unrelated inspection'}))
    job = {'id': 'unrelated-training', 'project_id': project['id'], 'status': 'running'}
    api.put_job(job)
    buffer = io.BytesIO()
    Image.new('RGB', (120, 80), 'gold').save(buffer, format='PNG')
    uploaded = good(client.post(f'/api/labels/datasets/{dataset["id"]}/images',
                               files=[('files', ('part.png', buffer.getvalue(), 'image/png'))]))
    image = uploaded['images'][0]
    good(client.put(f'/api/labels/datasets/{dataset["id"]}/images/{image["id"]}',
                    json={'boxes': [], 'label': 'normal', 'reviewed': True}))
    current = good(client.get(f'/api/projects/{project["id"]}'))
    assert current['images'] == []
    assert current['image_sets'] == project['image_sets']
    assert current['revision'] == project['revision']
    job['status'] = 'completed'
    api.put_job(job)
    good(client.delete(f'/api/projects/{project["id"]}'))
    assert client.get(image['url']).status_code == 200
    assert good(client.get(f'/api/labels/datasets/{dataset["id"]}'))['labeled_count'] == 1
    response = client.get(f'/api/labels/datasets/{dataset["id"]}/export')
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as exported:
        assert not any(name.endswith('.png') for name in exported.namelist())
        rows = list(csv.DictReader(io.StringIO(exported.read('labels.csv').decode('utf-8-sig'))))
        assert rows == [{'image_path': 'part.png', 'label': 'normal'}]
