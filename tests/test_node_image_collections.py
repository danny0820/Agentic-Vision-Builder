from test_lifecycle import workspace, good, add_samples


def test_node_collections_survive_selection_changes_and_scoped_removal(workspace):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'Node upload isolation'}))['id']
    ids = add_samples(pid)
    project = good(client.get(f'/api/projects/{pid}'))
    collections = {key: list(value) for key, value in project['image_sets'].items()}
    project['image_collections'] = collections
    project['image_sets']['test'] = []
    saved = good(client.put(f'/api/projects/{pid}', json=project))
    assert saved['image_collections'] == collections
    assert saved['workspaces']['patchcore:train']['image_collections'] == collections
    good(client.post(f'/api/projects/{pid}/images/remove-batch', json={'image_ids': collections['train']}))
    after = good(client.get(f'/api/projects/{pid}'))
    assert after['image_collections'] == {**collections, 'train': []}
    assert after['workspaces']['patchcore:train']['image_collections'] == {**collections, 'train': []}
    assert {image['id'] for image in after['images']} == set(ids) - set(collections['train'])


def test_node_collections_reject_foreign_images(workspace):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'Node isolation'}))['id']
    other = good(client.post('/api/projects', json={'name': 'Other'}))['id']
    foreign = add_samples(other)[0]
    project = good(client.get(f'/api/projects/{pid}'))
    project['image_collections'] = {'train': [foreign], 'calibration': [], 'test': []}
    assert client.put(f'/api/projects/{pid}', json=project).status_code == 404
