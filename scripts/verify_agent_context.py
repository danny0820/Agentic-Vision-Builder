"""Isolated context/result contract regressions; never performs inference."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def require_feature(name):
    assert importlib.util.find_spec(name), f'Missing approved service: {name}'


def state(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else '<directory>'
            for p in root.rglob('*')}


def run_context_checks(api):
    require_feature('backend.agent_context')
    from backend.agent_context import AgentViewContext, collect_context
    from backend.agent_diagnostics import diagnose
    from fastapi import HTTPException
    first = api.create_project(api.Name(name='context fixture'))['id']
    other = api.create_project(api.Name(name='other fixture'))['id']
    before = state(api.ROOT)
    context = collect_context(api, first)
    codes = {d.code for d in diagnose(context)}
    assert {'NO_VALID_VERSION', 'NO_IMAGES', 'NO_VIDEO'} <= codes
    assert state(api.ROOT) == before, 'read-only context changed persisted state'
    assert not (api.ROOT / first).exists(), 'snapshot created a project directory'
    with api.db() as connection:
        connection.execute('INSERT INTO versions VALUES(?,?,?)', ('invalid', first, json.dumps({
            'id': 'invalid', 'name': 'lost', 'artifact_id': 'missing', 'method': 'classifier'})))
        connection.execute('INSERT INTO images VALUES(?,?,?,?,?,?,?,?)',
                           ('missing-image', first, 'a.png', 'abc', 8, 8, '{}', 0))
        connection.execute('INSERT INTO jobs VALUES(?,?,?)', ('busy-other', other, json.dumps({
            'id': 'busy-other', 'project_id': other, 'status': 'running', 'kind': 'inference'})))
        connection.execute('INSERT INTO realtime_videos VALUES(?,?,?)', ('other-video', other,
                           json.dumps({'id': 'other-video', 'name': 'secret', 'path': 'C:/secret.mp4', 'source': 'local'})))
        connection.execute('INSERT INTO realtime_videos VALUES(?,?,?)', ('lost-video', first,
                           json.dumps({'id': 'lost-video', 'name': 'lost', 'filename': 'absent.mp4', 'source': 'upload'})))
        connection.execute('INSERT INTO pipelines VALUES(?,?,?)', ('broken-flow', first,
                           json.dumps({'id': 'broken-flow', 'name': 'broken', 'nodes': [], 'edges': [], 'content_hash': 'broken'})))
    project = api.load_project(first)
    project.image_sets.test = ['removed']
    api.store_project(first, project)
    before = state(api.ROOT)
    context = collect_context(api, first)
    codes = {d.code for d in diagnose(context)}
    assert {'INVALID_VERSION', 'MISSING_IMAGE_SOURCE', 'GLOBAL_BUSY', 'INVALID_VIDEO_SOURCE',
            'INVALID_PIPELINE', 'INVALID_SOURCE_SELECTION'} <= codes
    assert context.global_busy['other_projects_busy']
    assert context.dataset_summary['image_ids'] == ['missing-image']
    assert context.invalid_versions[0]['id'] == 'invalid'
    assert all(e.resource_id != 'busy-other' for e in context.evidence)
    assert 'C:/secret' not in context.model_dump_json()
    for view in (AgentViewContext(project_id=other),
                 AgentViewContext(project_id=first, video_id='other-video'),
                 AgentViewContext(project_id=first, job_id='busy-other')):
        try:
            collect_context(api, first, view)
        except HTTPException as exc:
            assert exc.status_code == 422
        else:
            raise AssertionError('cross-project view context accepted')
    assert state(api.ROOT) == before, 'diagnostics changed persisted state'
    from fastapi.testclient import TestClient
    with TestClient(api.app) as client:
        response = client.get(f'/api/projects/{first}/agent/context')
        assert response.status_code == 200 and response.json()['context']['project_id'] == first
    assert state(api.ROOT) == before, 'GET context wrote persisted state'
    original = api.load_project
    reads = 0

    def changing(pid):
        nonlocal reads
        project = original(pid)
        if pid == first:
            reads += 1
            project.revision = reads
        return project

    with patch.object(api, 'load_project', changing):
        try:
            collect_context(api, first)
        except HTTPException as exc:
            assert exc.status_code == 409
        else:
            raise AssertionError('continuously changing revision accepted')
    assert reads < 30, 'revision retry was not bounded'
    reads = 0

    def changes_once(pid):
        nonlocal reads
        project = original(pid)
        if pid == first:
            reads += 1
            project.revision = 0 if reads == 1 else 1
        return project

    with patch.object(api, 'load_project', changes_once):
        assert collect_context(api, first).project_revision == 1
    assert reads == 4, 'stable retry should read the project twice per attempt'
    print('context: PASS empty, unavailable source/version, cross-project selection, busy isolation, zero writes, revision retry')


def run_result_checks(api):
    require_feature('backend.agent_results')
    from backend.agent_results import ResultSource, collect_result_context
    from backend.agent_context import collect_context
    from backend.contracts import Project, template
    from backend import lifecycle
    from fastapi import HTTPException
    pid = api.create_project(api.Name(name='results fixture'))['id']
    recipe = Project(method='classifier', mode='inference', workflow=template('classifier', False, 'inference'))
    rules = lifecycle.Rules(normal_classes=['OK'])
    # Metadata fixture bytes are hashed for resource validity; never loaded as weights.
    directory = api.ROOT / pid / 'fixture-model' / 'artifact'
    directory.mkdir(parents=True)
    weight = directory / 'model.pt'
    weight.write_bytes(b'contract fixture, not model weights')
    artifact = {'id': 'fixture-artifact', 'job_id': 'fixture-model', 'method': 'classifier',
                'sources': [], 'config': {'size': 224}, 'recipe': recipe.model_dump(),
                'metadata': {'checkpoint_sha256': lifecycle.sha(weight), 'class_names': ['OK', 'NG']}}
    version = {'id': 'fixture-version', 'name': 'fixed rules', 'method': 'classifier',
               'artifact_id': artifact['id'], 'rules': rules.model_dump(), 'recipe': recipe.model_dump()}
    lifecycle.save_record('artifacts', pid, artifact)
    lifecycle.save_record('versions', pid, version)
    rows = [
        {'image_id': 'a', 'actual': 'OK', 'actual_class': 'OK', 'classes': [{'name': 'OK', 'confidence': .9}, {'name': 'NG', 'confidence': .1}], 'decision': 'OK'},
        {'image_id': 'b', 'actual': 'NG', 'actual_class': 'NG', 'classes': [{'name': 'OK', 'confidence': .9}, {'name': 'NG', 'confidence': .1}], 'decision': 'OK'},
    ]
    fixtures = {'labeled': rows, 'unlabeled': [{**r, 'actual': 'unknown', 'actual_class': None} for r in rows],
                'partial': rows + [{'image_id': 'c', 'actual': 'NG', 'error': 'fixture failure', 'decision': 'UNKNOWN'}],
                'unknown': [{'image_id': 'd', 'actual': 'OK', 'decision': 'UNKNOWN', 'classes': [{'name': 'OK', 'confidence': .1}, {'name': 'NG', 'confidence': .05}]}],
                'zero': []}
    for name, results in fixtures.items():
        api.put_job({'id': name, 'project_id': pid, 'status': 'completed', 'kind': 'inference',
                     'method': 'classifier', 'split': 'test', 'sources': [], 'snapshot': recipe.model_dump(),
                     'version_id': version['id'], 'artifact_id': artifact['id'], 'results': results})
    with api.db() as connection:
        connection.execute('INSERT INTO realtime_sessions VALUES(?,?,?)', ('video-result', pid, json.dumps({
            'id': 'video-result', 'project_id': pid, 'status': 'completed', 'processed_frames': 12,
            'captured_frames': 15, 'dropped_frames': 3, 'last_result': {'secret': 'must not expose'},
            'source': {'kind': 'video', 'video_id': 'v'}})))
    before = state(api.ROOT)
    contexts = {name: collect_result_context(api, ResultSource(project_id=pid, kind='job', resource_id=name))
                for name in fixtures}
    assert contexts['labeled'].metrics['accuracy'] == .5
    assert contexts['labeled'].label_coverage['quality_labeled'] == 2
    assert contexts['unlabeled'].metrics['accuracy'] is None
    assert contexts['partial'].failed == 1
    assert contexts['unknown'].metrics['accuracy'] is None
    assert contexts['zero'].processed == 0 and contexts['zero'].metrics['accuracy'] is None
    assert contexts['partial'].label_coverage['quality_labeled'] == 3
    assert contexts['partial'].label_coverage['quality_evaluated'] == 2
    assert contexts['unknown'].counts['unknown'] == 1 and contexts['unknown'].failed == 0
    video = collect_result_context(api, ResultSource(project_id=pid, kind='session', resource_id='video-result'))
    assert video.processed == 12 and 'accuracy' not in video.metrics
    assert 'secret' not in video.model_dump_json()
    for context in [*contexts.values(), video]:
        assert len(context.example_result_ids) <= 5
        assert context.summary and context.evidence
    context = collect_context(api, pid)
    assert [row['id'] for row in context.valid_versions] == [version['id']]
    assert context.sessions_summary['recent'][0]['failed'] is None, 'unrecorded frame failures must remain unknown'
    assert state(api.ROOT) == before, 'result/context collection changed persisted state'
    project = api.load_project(pid)
    project.threshold = 100
    project.method = 'patchcore'
    api.store_project(pid, project)
    assert collect_result_context(api, ResultSource(project_id=pid, kind='job', resource_id='labeled')).metrics['accuracy'] == .5
    other = api.create_project(api.Name(name='other results'))['id']
    try:
        collect_result_context(api, ResultSource(project_id=other, kind='job', resource_id='labeled'))
    except HTTPException as exc:
        assert exc.status_code == 404
    else:
        raise AssertionError('cross-project result accepted')
    # Exclude deliberate fixture creation above from read-only comparison.
    before = state(api.ROOT)
    collect_result_context(api, ResultSource(project_id=pid, kind='job', resource_id='labeled'))
    assert state(api.ROOT) == before
    from fastapi.testclient import TestClient
    with TestClient(api.app) as client:
        response = client.get(f'/api/projects/{pid}/agent/results/job/labeled')
        assert response.status_code == 200 and response.json()['metrics']['accuracy'] == .5
        assert client.get(f'/api/projects/{other}/agent/results/job/labeled').status_code == 404
    assert state(api.ROOT) == before, 'GET results wrote persisted state'
    detector_recipe = Project(method='detector', mode='inference', workflow=template('detector', False, 'inference'))
    detector_rules = lifecycle.Rules(class_names=['part'])
    detector_artifact = {**artifact, 'id': 'detector-artifact', 'method': 'detector',
                         'recipe': detector_recipe.model_dump(),
                         'metadata': {**artifact['metadata'], 'class_names': ['part']}}
    detector_version = {**version, 'id': 'detector-version', 'method': 'detector',
                        'artifact_id': detector_artifact['id'], 'rules': detector_rules.model_dump(),
                        'recipe': detector_recipe.model_dump()}
    lifecycle.save_record('artifacts', pid, detector_artifact)
    lifecycle.save_record('versions', pid, detector_version)
    api.put_job({'id': 'detector-result', 'project_id': pid, 'status': 'completed', 'kind': 'inference',
                 'method': 'detector', 'split': 'test', 'sources': [], 'snapshot': detector_recipe.model_dump(),
                 'version_id': detector_version['id'], 'artifact_id': detector_artifact['id'],
                 'results': [{'image_id': 'detection', 'actual': 'unknown', 'detection_reviewed': True,
                              'actual_boxes': [{'label': 'part', 'bbox': [0, 0, 10, 10]}],
                              'raw_detections': [{'name': 'part', 'confidence': .9, 'original_bbox': [0, 0, 10, 10]}]}]})
    detector = collect_result_context(api, ResultSource(project_id=pid, kind='job', resource_id='detector-result'))
    assert detector.metrics['accuracy'] is None
    assert detector.metrics['detection']['map50'] == 1
    assert detector.metrics['detection']['scope'] == 'stored_pipeline_predictions_within_frozen_roi'
    assert detector.label_coverage['detection_reviewed'] == 1
    weight.unlink()
    unavailable = collect_result_context(api, ResultSource(project_id=pid, kind='job', resource_id='labeled'))
    assert unavailable.metrics == {} and unavailable.processed == 2
    assert str(directory) not in unavailable.model_dump_json()
    api.put_job({'id': 'active-result', 'project_id': pid, 'status': 'running'})
    try:
        collect_result_context(api, ResultSource(project_id=pid, kind='job', resource_id='active-result'))
    except HTTPException as exc:
        assert exc.status_code == 409
    else:
        raise AssertionError('unfinished result accepted')
    print('results: PASS labeled, unlabeled, partial failure, UNKNOWN, zero, video counts, frozen rules, bounded evidence, project isolation, read-only')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', choices=('context', 'results', 'all'), default='all')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='inspectflow-agent-context-') as directory:
        os.environ['INSPECTFLOW_DATA'] = directory
        from backend import main as api
        try:
            if args.case in ('context', 'all'):
                run_context_checks(api)
            if args.case in ('results', 'all'):
                run_result_checks(api)
        finally:
            api.pool.shutdown(wait=True)


if __name__ == '__main__':
    main()
