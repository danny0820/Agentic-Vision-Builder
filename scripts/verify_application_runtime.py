"""Focused runtime regressions; synthetic fixtures do not measure model accuracy.

Run with the repository's activated Python 3.12 environment. No existing data,
models or original audit records are changed. Only the GPU prediction boundary
is replaced; preprocessing, graph persistence, state limits and rules are real.
"""
import contextlib
import copy
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest
import uuid
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from backend import application_agent, application_nodes, lifecycle, pipelines
from backend.contracts import Project, Workflow, Node, NodeData, Edge, Rect
from backend.custom_runner import MAX_STATE, params_with_defaults, validate_run_result
from backend.pipeline_runtime import PipelineExecutor, track_objects, validate_graph


def flow(*kinds):
    return {'name': 'regression', 'nodes': [
        {'id': f'n{i}', 'position': {'x': 0, 'y': 0}, 'data': {'kind': kind, 'params': {}}}
        for i, kind in enumerate(kinds)], 'edges': [
        {'id': f'e{i}', 'source': f'n{i}', 'target': f'n{i+1}'}
        for i in range(len(kinds)-1)]}


def recipe(kind='classifier'):
    kinds = ['input', 'crop', 'image_adjust', 'preprocess', kind]
    kinds += ['classification_decision'] if kind == 'classifier' else ['detection_filter', 'detection_decision']
    kinds += ['result']
    nodes = [Node(id=f'r{i}', data=NodeData(kind=value, size=64,
             brightness=40 if value == 'image_adjust' else 0)) for i, value in enumerate(kinds)]
    return Project(name='Regression fixture', method=kind, mode='inference',
        roi=Rect(x=.5, y=0, w=.5, h=1), workflow=Workflow(nodes=nodes,
        edges=[Edge(id=f'r{i}', source=f'r{i}', target=f'r{i+1}') for i in range(len(nodes)-1)]))


class FixtureAPI:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.lock = threading.RLock()
        self.project = recipe()

    def load_project(self, pid):
        return self.project

    def list_images(self, pid):
        return []

    def project_dir(self, pid):
        return self.directory

    def uid(self):
        return uuid.uuid4().hex

    @contextlib.contextmanager
    def db(self):
        with contextlib.closing(sqlite3.connect(self.directory / 'fixture.sqlite')) as connection:
            with connection:
                connection.row_factory = sqlite3.Row
                yield connection


class ApplicationRegression(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.api = FixtureAPI(self.temp.name)
        self.patches = [patch.object(pipelines, 'api', self.api), patch.object(lifecycle, 'api', self.api)]
        for item in self.patches:
            item.start()
        with self.api.db() as connection:
            for table in ('artifacts', 'versions', 'pipelines'):
                connection.execute(f'CREATE TABLE {table}(id TEXT PRIMARY KEY, project_id TEXT, body TEXT)')
            connection.execute('CREATE TABLE custom_node_versions(id TEXT, version INTEGER, body TEXT, PRIMARY KEY(id, version))')
            application_nodes.seed_definitions(connection)
        folder = self.api.directory / 'job' / 'artifact'
        folder.mkdir(parents=True)
        (folder / 'model.pt').write_bytes(b'fixture-only-not-real-weights')
        self.artifact = {'id': 'artifact', 'job_id': 'job', 'method': 'classifier', 'sources': [],
            'recipe': recipe().model_dump(), 'config': {'size': 64, 'device': 'cpu'},
            'metadata': {'checkpoint_sha256': hashlib.sha256((folder / 'model.pt').read_bytes()).hexdigest(),
                         'class_names': ['A', 'B']}}
        lifecycle.save_record('artifacts', 'p', self.artifact)

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def bind_custom(self, node, identifier):
        node['data'].update(definition_id=identifier, definition_version=1)

    def test_manual_save_requires_crossed_events(self):
        graph = flow('input', 'custom_logic', 'result')
        self.bind_custom(graph['nodes'][1], 'application-product-count')
        with self.assertRaisesRegex(ValueError, 'crossed_events'):
            pipelines.save_pipeline('p', pipelines.PipelineCreate.model_validate(graph))

    def test_native_unknown_parameter_rejected(self):
        graph = flow('input', 'detector', 'result')
        graph['nodes'][1]['data']['params'] = {'confidance': .9}
        with self.assertRaisesRegex(ValueError, 'confidance|不支援'):
            validate_graph(graph)

    def test_duplicate_line_ids_rejected(self):
        graph = flow('input', 'detector', 'tracker', 'custom_logic', 'custom_logic', 'result')
        artifact = {**self.artifact, 'method': 'detector', 'recipe': recipe('detector').model_dump()}
        lifecycle.save_record('artifacts', 'p', artifact)
        graph['nodes'][1]['data']['artifact_id'] = 'artifact'
        for node in graph['nodes'][3:5]:
            self.bind_custom(node, 'application-line-crossing')
        with self.assertRaisesRegex(ValueError, 'line_id|識別碼'):
            pipelines.save_pipeline('p', pipelines.PipelineCreate.model_validate(graph))

    def test_frame_cache_includes_shape_and_dtype(self):
        for left, right in [
            (np.zeros((4, 6, 3), np.uint8), np.zeros((6, 4, 3), np.uint8)),
            (np.zeros((4, 6, 3), np.int32), np.zeros((4, 6, 3), np.float32))]:
            with self.subTest(dtype=str(right.dtype), shape=right.shape):
                executor = PipelineExecutor(flow('input', 'result'), {})
                executor.process(left, 1)
                with self.assertRaisesRegex(ValueError, 'frame_id'):
                    executor.process(right, 1)

    def test_classifier_uses_frozen_preprocessing(self):
        graph = flow('input', 'classifier', 'result')
        original = np.full((80, 100, 3), 10, np.uint8)
        original[:, 50:] = 60
        resource = lifecycle.artifact_resource('p', self.artifact)
        captured = []
        def predict(kind, image, *args, **kwargs):
            captured.append(image.copy())
            return {'classes': [{'name': 'A', 'confidence': .99}]}
        with patch('backend.pipeline_runtime.supervised.predict', side_effect=predict):
            result = PipelineExecutor(graph, {'n1': resource}).process(original, 1)
        self.assertEqual(captured[0].shape, (80, 50, 3))
        self.assertTrue(np.all(captured[0] == 100))
        self.assertEqual(result['objects'][0]['classification']['label'], 'A')

    def test_detector_crop_coordinates_return_to_original_frame(self):
        graph = flow('input', 'detection_roi', 'detector', 'result')
        graph['nodes'][1]['data']['params'] = {'roi': {'x': .5, 'y': 0, 'w': .5, 'h': 1}}
        resource = {**lifecycle.artifact_resource('p', self.artifact),
                    'method': 'detector', 'recipe': recipe('detector').model_dump()}
        prediction = {'detections': [{'name': 'A', 'confidence': .99, 'bbox': [0, 0, 40, 80]}]}
        with patch('backend.pipeline_runtime.supervised.predict', return_value=prediction):
            result = PipelineExecutor(graph, {'n2': resource}).process(np.zeros((80, 100, 3), np.uint8), 1)
        self.assertEqual([item['bbox'] for item in result['objects']], [[50., 0., 90., 80.]])

    def test_published_version_binding_freezes_and_applies_rules(self):
        version = {'id': 'version', 'name': 'calibrated', 'artifact_id': 'artifact', 'method': 'classifier',
            'recipe': lifecycle.apply_rules(recipe(), lifecycle.Rules(confidence=.95, normal_classes=['A'])).model_dump(),
            'rules': lifecycle.Rules(confidence=.95, normal_classes=['A']).model_dump(), 'calibration_sources': []}
        lifecycle.save_record('versions', 'p', version)
        graph = flow('input', 'classifier', 'result')
        graph['nodes'][1]['data']['version_id'] = 'version'
        saved = pipelines.save_pipeline('p', pipelines.PipelineCreate.model_validate(graph))
        self.assertEqual(saved['nodes'][1]['data']['version_snapshot'], version)
        prediction = {'classes': [{'name': 'A', 'confidence': .8}, {'name': 'B', 'confidence': .2}]}
        with patch('backend.pipeline_runtime.supervised.predict', return_value=prediction):
            result = pipelines.build_executor('p', saved).process(np.zeros((80, 100, 3), np.uint8), 1)
        self.assertEqual(result['objects'][0]['classification']['decision'], 'UNKNOWN')
        version['rules']['confidence'] = .1
        lifecycle.save_record('versions', 'p', version)
        with self.assertRaisesRegex(ValueError, '版本|變更'):
            pipelines.build_executor('p', saved)

    def test_counting_retains_4096_ids_and_rejects_capacity_without_forgetting(self):
        for identifier in ('application-product-count', 'application-line-contact-count'):
            with self.subTest(definition=identifier):
                definition = next(item for item in application_nodes.standard_definitions() if item['id'] == identifier)
                namespace = {}
                exec(definition['code'], namespace)
                params = params_with_defaults({'max_keys': 4096}, definition['params_schema'])
                params.update(line_id='L' * 120, line={'x1': 50, 'y1': 0, 'x2': 50, 'y2': 100})
                state = {}
                for start in range(0, 4096, 256):
                    frame = {'run_epoch': 'e' * 32, 'frame_id': start + 1}
                    identities = [str(index).zfill(32) for index in range(start, start + 256)]
                    payload = {'frame': frame, 'events': [{'type': 'crossed', 'run_epoch': frame['run_epoch'],
                        'track_id': key, 'line_id': 'L' * 120, 'label': 'A'} for key in identities],
                        'objects': [{'track_id': key, 'observed': True, 'bbox': [40, 40, 60, 60], 'label': 'A'}
                                    for key in identities]}
                    result = validate_run_result(namespace['run'](payload, state, params))
                    state = result['state']
                self.assertEqual(state['total'], 4096)
                self.assertEqual(namespace['run'](payload, state, params)['metrics']['total'], 4096)
                payload['events'][0]['track_id'] = 'new'
                payload['objects'][0]['track_id'] = 'new'
                with self.assertRaises(ValueError):
                    namespace['run'](payload, state, params)
                self.assertEqual(state['total'], 4096)

    def test_optional_class_agnostic_tracking_preserves_identity(self):
        def item(label):
            return {'bbox': [20, 20, 40, 40], 'label': label}
        for enabled, expected in [(False, '2'), (True, '1')]:
            state = {}
            track_objects([item('A')], state, {'class_agnostic': enabled}, 100, 100)
            objects = [item('B')]
            track_objects(objects, state, {'class_agnostic': enabled}, 100, 100)
            self.assertEqual(objects[0]['track_id'], expected)

    def test_optional_class_agnostic_detection_deduplicates_overlapping_labels(self):
        graph = flow('input', 'detector', 'result')
        resource = {'config': {'size': 64}, 'model_path': 'fixture'}
        prediction = {'detections': [
            {'bbox': [20, 20, 40, 40], 'name': 'A', 'confidence': .9},
            {'bbox': [21, 20, 41, 40], 'name': 'B', 'confidence': .8},
            {'bbox': [70, 20, 90, 40], 'name': 'B', 'confidence': .7}]}
        for enabled, expected in [(False, 3), (True, 2)]:
            graph['nodes'][1]['data']['params'] = {'class_agnostic_nms': enabled}
            with patch('backend.pipeline_runtime.supervised.predict', return_value=prediction):
                result = PipelineExecutor(graph, {'n1': resource}).process(np.zeros((100, 100, 3), np.uint8), 1)
            self.assertEqual(len(result['objects']), expected)

    def test_agent_catalog_and_draft_support_published_version(self):
        version = {'id': 'published', 'name': 'published fixture', 'method': 'classifier',
                   'artifact_id': 'artifact', 'recipe': recipe().model_dump(), 'rules': {}, 'calibration_sources': []}
        lifecycle.save_record('versions', 'p', version)
        context = application_agent.catalog(self.api, 'p')
        self.assertEqual(context['published_versions'][0]['id'], 'published')
        graph = flow('input', 'classifier', 'result')
        graph['nodes'][1]['data']['version_id'] = 'published'
        request = application_agent.ApplicationRecipe.model_validate({**graph, 'summary': 'fixture'})
        draft = application_agent.validated_plan(self.api, request, context)
        self.assertTrue(draft['ready'])
        self.assertEqual(draft['nodes'][1]['data']['artifact_id'], 'artifact')

    def test_agent_rejects_duplicate_line_ids_using_shared_validation(self):
        graph = flow('input', 'detector', 'tracker', 'custom_logic', 'custom_logic', 'result')
        for node in graph['nodes'][3:5]:
            self.bind_custom(node, 'application-line-crossing')
        request = application_agent.ApplicationRecipe.model_validate({**graph, 'summary': 'fixture'})
        with self.assertRaisesRegex(ValueError, 'line_id|識別碼'):
            application_agent.validated_plan(self.api, request, application_agent.catalog(self.api, 'p'))

    def test_published_detector_threshold_default_and_classes_are_honored(self):
        artifact = {**self.artifact, 'method': 'detector', 'recipe': recipe('detector').model_dump()}
        lifecycle.save_record('artifacts', 'p', artifact)
        version = {'id': 'detector-version', 'name': 'sensitive', 'method': 'detector', 'artifact_id': 'artifact',
            'recipe': lifecycle.apply_rules(recipe('detector'), lifecycle.Rules(confidence=.1, class_names=['A'], expected_count=1)).model_dump(),
            'rules': lifecycle.Rules(confidence=.1, class_names=['A'], expected_count=1).model_dump(), 'calibration_sources': []}
        lifecycle.save_record('versions', 'p', version)
        graph = flow('input', 'detector', 'result')
        graph['nodes'][1]['data']['version_id'] = 'detector-version'
        saved = pipelines.save_pipeline('p', pipelines.PipelineCreate.model_validate(graph))
        prediction = {'detections': [
            {'name': 'A', 'confidence': .2, 'bbox': [0, 0, 30, 30]},
            {'name': 'B', 'confidence': .9, 'bbox': [0, 40, 30, 70]}]}
        with patch('backend.pipeline_runtime.supervised.predict', return_value=prediction):
            result = pipelines.build_executor('p', saved).process(np.zeros((80, 100, 3), np.uint8), 1)
        self.assertEqual([item['label'] for item in result['objects']], ['A'])
        self.assertEqual(result['outputs']['n1']['decision'], 'OK')

    def test_oversized_custom_state_still_fails_closed(self):
        with self.assertRaisesRegex(ValueError, 'state'):
            validate_run_result({'outputs': {}, 'events': [], 'metrics': {},
                                 'state': {'unbounded': 'x' * MAX_STATE}})

    def test_legacy_definition_without_capabilities_remains_usable(self):
        legacy = {'id': 'legacy', 'version': 1, 'name': 'Legacy transform',
                  'params_schema': {'type': 'object'}, 'initial_state': {},
                  'code': 'def run(payload, state, params):\n    return {"outputs": {}, "state": {}, "events": [], "metrics": {}}'}
        graph = flow('input', 'custom_logic', 'result')
        graph['nodes'][1]['data']['definition_snapshot'] = legacy
        self.assertEqual(len(validate_graph(graph)), 3)

    def test_detector_inherits_frozen_iou_unless_explicitly_overridden(self):
        graph = flow('input', 'detector', 'result')
        frozen = recipe('detector')
        next(node for node in frozen.workflow.nodes if node.data.kind == 'detector').data.iou = .5
        resource = {'config': {'size': 64}, 'model_path': 'fixture', 'recipe': frozen.model_dump()}
        prediction = {'detections': [
            {'bbox': [0, 20, 20, 40], 'name': 'A', 'confidence': .9},
            {'bbox': [5, 20, 25, 40], 'name': 'B', 'confidence': .8}]}
        for params, count in [({'class_agnostic_nms': True}, 1),
                              ({'class_agnostic_nms': True, 'iou': .7}, 2)]:
            graph['nodes'][1]['data']['params'] = params
            with patch('backend.pipeline_runtime.supervised.predict', return_value=prediction):
                result = PipelineExecutor(graph, {'n1': resource}).process(np.zeros((100, 100, 3), np.uint8), 1)
            self.assertEqual(len(result['objects']), count)


if __name__ == '__main__':
    unittest.main(verbosity=2)
