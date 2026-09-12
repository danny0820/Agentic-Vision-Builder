import copy

import pytest

from backend.contracts import Workspace, template
from test_lifecycle import workspace, good, add_samples, api, lifecycle, switch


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


@pytest.mark.parametrize('method', ['patchcore', 'classifier', 'detector'])
@pytest.mark.parametrize('current_mode', ['train', 'inference'])
@pytest.mark.parametrize('legacy_collections', [False, True])
def test_version_activation_preserves_inference_node_images(
        workspace, monkeypatch, method, current_mode, legacy_collections):
    client, _ = workspace
    pid = good(client.post('/api/projects', json={'name': 'Version input isolation'}))['id']
    ids = add_samples(pid)
    selected = {'train': [], 'calibration': [], 'test': [ids[-1]]}
    collections = None if legacy_collections else {
        'train': [], 'calibration': [], 'test': ids[-2:],
    }
    switch(client, pid, method, 'inference', image_sets=selected,
           image_collections=collections, threshold=99,
           roi={'x': 0, 'y': 0, 'w': 1, 'h': 1})
    before = switch(client, pid, method, current_mode)
    train_before = copy.deepcopy(before['workspaces'][f'{method}:train'])

    # Saved recipes originate in Train. Their old image lists are not the live
    # inference input, while ROI, model settings and quality rules are frozen.
    frozen = Workspace(workflow=template(method, False, 'inference'), threshold=.6,
                       roi={'x': .1, 'y': .2, 'w': .7, 'h': .6},
                       image_sets={'train': ids[:2], 'calibration': ids[2:4], 'test': []},
                       image_collections={'train': ids[:2], 'calibration': ids[2:4], 'test': []})
    frozen.training.size = 64
    for node in frozen.workflow.nodes:
        if node.data.kind == 'preprocess':
            node.data.size = 64
        if node.data.kind in ('classification_decision', 'detection_filter', 'detection_decision'):
            node.data.confidence = .8
            node.data.expected_count = 2
    version = {'id': 'isolated-version', 'method': method, 'recipe': frozen.model_dump()}
    lifecycle.save_record('versions', pid, version)
    # Model-file/source integrity is covered by lifecycle tests; this regression
    # exercises the real activation route, SQLite persistence and workspace merge.
    monkeypatch.setattr(lifecycle, 'version_valid', lambda *args: (True, None))

    for _ in range(2):  # Selecting the same version again must also keep uploads.
        activated = good(client.post(f'/api/projects/{pid}/versions/{version["id"]}/activate'))
        restored = good(client.get(f'/api/projects/{pid}'))
        for detail in (activated, restored):
            inference = detail['workspaces'][f'{method}:inference']
            assert inference['image_sets'] == selected
            assert inference['image_collections'] == collections
            assert inference['roi'] == frozen.roi.model_dump()
            assert inference['threshold'] == .6 and inference['training']['size'] == 64
            assert inference['workflow'] == frozen.workflow.model_dump()
            assert detail['active_versions'][method] == version['id']
            assert detail['workspaces'][f'{method}:train'] == train_before
            if current_mode == 'inference':
                assert detail['image_sets'] == selected
                assert detail['image_collections'] == collections
            else:
                assert detail['image_sets'] == train_before['image_sets']
        assert {image['id'] for image in restored['images']} == set(ids)
        assert lifecycle.record('versions', pid, version['id'])['recipe'] == frozen.model_dump()
