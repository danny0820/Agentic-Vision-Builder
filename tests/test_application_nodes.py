"""Reusable application nodes remain editable and execute through the real ABI."""

from contextlib import contextmanager
import copy
import sqlite3
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from backend import custom_nodes
from backend.custom_node_checks import check_generated_definition, frame_payload, observed
from backend.custom_runner import CustomRunner, pixel_params


@pytest.fixture
def library(tmp_path):
    @contextmanager
    def db():
        connection = sqlite3.connect(tmp_path / 'library.sqlite')
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    api = SimpleNamespace(db=db)
    app = FastAPI()
    custom_nodes.register(app, api)
    with TestClient(app) as client:
        yield client, api


def by_purpose(client):
    definitions = client.get('/api/custom-nodes').json()
    assert len(definitions) == 4, 'fresh libraries need all editable application nodes'
    return {item['purpose']: item for item in definitions}


def test_seeded_nodes_can_be_edited_and_restart_preserves_latest_version(library):
    client, api = library
    nodes = by_purpose(client)
    assert set(nodes) == {'crossing', 'count', 'classification', 'generic'}
    crossing = nodes['crossing']
    assert crossing['requirements'] == {'requires': ['tracking'], 'provides': ['crossed_events']}
    update = {**crossing, 'name': '我的產線計數線', 'base_version': 1}
    update['params_schema']['properties']['margin']['default'] = 4
    saved = client.post(f"/api/custom-nodes/{crossing['id']}/versions", json=update)
    assert saved.status_code == 200, saved.text
    assert saved.json()['version'] == 2
    restarted = FastAPI()
    custom_nodes.register(restarted, api)
    with TestClient(restarted) as new_client:
        current = by_purpose(new_client)['crossing']
        assert current['version'] == 2
        assert current['name'] == '我的產線計數線'
        assert current['params_schema']['properties']['margin']['default'] == 4
        original = new_client.get(f"/api/custom-nodes/{crossing['id']}/versions/1").json()
        assert original['params_schema']['properties']['margin']['default'] == 2
    with api.db() as connection:
        assert connection.execute('SELECT COUNT(*) FROM custom_node_versions').fetchone()[0] == 5


@pytest.mark.parametrize('purpose', ['crossing', 'count', 'classification'])
def test_seeded_nodes_pass_independent_sandbox_acceptance(library, purpose):
    definition = by_purpose(library[0])[purpose]
    result = check_generated_definition(definition, purpose)
    assert result['passed'], result


@pytest.mark.parametrize('purpose', ['crossing', 'count', 'classification', 'generic'])
def test_seeded_nodes_ship_runnable_expected_examples(library, purpose):
    definition = by_purpose(library[0])[purpose]
    assert all(case.get('expected') for case in definition['tests'])
    result = custom_nodes.test_definition(definition)
    assert result['passed'], result


def test_classification_crossing_and_count_compose_without_a_flow_template(library):
    nodes = by_purpose(library[0])
    states = {purpose: copy.deepcopy(node['initial_state']) for purpose, node in nodes.items()}
    config = {'classification': {'routes': {'apple': 'fruit'}, 'default_threshold': .8},
              'crossing': {'direction': 'positive'}, 'count': {}}
    with CustomRunner() as runner:
        for index, x in enumerate([70, 30, 70, 30], 1):
            objects = [{**observed(x), 'classification': {'label': 'apple', 'confidence': .95}},
                       {**observed(x, 65), 'object_id': 'unknown', 'track_id': 'unknown',
                        'classification': {'label': 'apple', 'confidence': .4}}]
            payload = frame_payload(index, objects)
            for purpose in ('classification', 'crossing', 'count'):
                definition = nodes[purpose]
                params = pixel_params(config[purpose], definition['params_schema'], payload['frame'])
                result = runner.run(definition, payload, states[purpose], params)
                states[purpose] = result['state']
                if 'objects' in result['outputs']:
                    payload['objects'] = result['outputs']['objects']
                payload['events'].extend(result['events'])
            expected = {'total': 0, 'by_class': {}} if index == 1 else {
                'total': 2, 'by_class': {'apple': 1, 'UNKNOWN': 1}}
            assert result['metrics'] == expected


def test_crossing_does_not_mix_track_identity_or_changed_geometry(library):
    node = by_purpose(library[0])['crossing']
    params = pixel_params({}, node['params_schema'], {'width': 100, 'height': 100})
    with CustomRunner() as runner:
        first = runner.run(node, frame_payload(1, [observed(70)]), {}, params)
        # An opaque string ID is not the integer ID from the previous frame.
        obj = {**observed(30), 'track_id': '7'}
        second = runner.run(node, frame_payload(2, [obj]), first['state'], params)
        assert second['events'] == []
        # Moving a line or restarting its epoch must not manufacture a crossing.
        changed = {**params, 'line': {'x1': 60, 'y1': 20, 'x2': 60, 'y2': 80}}
        third = runner.run(node, frame_payload(3, [observed(30)]), second['state'], changed)
        assert third['events'] == []
        payload = frame_payload(4, [observed(70)])
        payload['frame']['run_epoch'] = 'new-epoch'
        fourth = runner.run(node, payload, third['state'], changed)
        assert fourth['events'] == []


@pytest.mark.parametrize(('points', 'expected_count'), [
    ([(70, 50), (50, 50), (52, 95), (30, 95)], 0),
    ([(70, 50), (49, 50), (30, 95)], 1),
])
def test_crossing_requires_passing_finite_segment_not_merely_touching_it(library, points, expected_count):
    node = by_purpose(library[0])['crossing']
    params = pixel_params({}, node['params_schema'], {'width': 100, 'height': 100})
    state, events = {}, []
    with CustomRunner() as runner:
        for index, (x, y) in enumerate(points, 1):
            result = runner.run(node, frame_payload(index, [observed(x, y)]), state, params)
            state = result['state']
            events.extend(result['events'])
    assert len(events) == expected_count


def test_counter_rejects_malformed_crossing_instead_of_silently_deduplicating(library):
    node = by_purpose(library[0])['count']
    for event in [{'type': 'crossed'}, {'type': 'crossed', 'track_id': None,
                   'line_id': 'line', 'run_epoch': 'epoch'}]:
        with CustomRunner() as runner:
            with pytest.raises(ValueError, match='track_id|run_epoch|line_id'):
                runner.run(node, frame_payload(events=[event]), {}, {})


def test_classification_rejects_invalid_route_threshold_configuration(library):
    node = by_purpose(library[0])['classification']
    for params in [{'thresholds': {'apple': True}}, {'thresholds': {'apple': 2}},
                   {'routes': {'apple': ''}}, {'routes': {'apple': 42}}]:
        with CustomRunner() as runner:
            with pytest.raises(ValueError, match='threshold|route'):
                runner.run(node, frame_payload(), {}, params)
