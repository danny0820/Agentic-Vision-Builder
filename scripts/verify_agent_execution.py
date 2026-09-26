"""Isolated checks for bounded proposals and durable task orchestration.

Execution counters below deliberately do not establish model accuracy.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def rejected(call):
    from fastapi import HTTPException
    from pydantic import ValidationError
    try:
        call()
    except (ValueError, HTTPException, ValidationError):
        return
    raise AssertionError('Unsafe request was accepted')


def run(case='all'):
    assert importlib.util.find_spec('backend.agent_actions'), 'Bounded action contract is missing'
    assert importlib.util.find_spec('backend.agent_tasks'), 'Durable agent tasks are missing'
    with tempfile.TemporaryDirectory(prefix='inspectflow-agent-execution-') as directory:
        os.environ['INSPECTFLOW_DATA'] = directory
        from backend import main as api, lifecycle, agent_actions as actions, agent_tasks as tasks
        from backend.contracts import Project, template
        from pydantic import TypeAdapter
        import numpy as np
        adapter = TypeAdapter(actions.ActionDraft)
        pid = api.create_project(api.Name(name='Agent regression'))['id']
        other = api.create_project(api.Name(name='Other project'))['id']
        iid = api.add_image(pid, 'test.png', np.zeros((20, 20, 3), dtype=np.uint8))
        foreign = api.add_image(other, 'other.png', np.ones((20, 20, 3), dtype=np.uint8))
        recipe = Project(method='classifier', mode='inference', workflow=template('classifier'))
        artifact = {'id': 'artifact', 'method': 'classifier', 'job_id': 'trained', 'sources': [],
                    'config': {}, 'recipe': recipe.model_dump(), 'metadata': {}}
        version = {'id': 'version', 'name': 'Saved version', 'method': 'classifier',
                   'artifact_id': artifact['id'], 'recipe': recipe.model_dump(),
                   'rules': {}, 'recognition_only': True, 'calibration_sources': []}
        lifecycle.save_record('artifacts', pid, artifact)
        lifecycle.save_record('versions', pid, version)
        resource = {**artifact, 'directory': Path(directory), 'model_path': str(Path(directory)/'model.pt')}
        context = SimpleNamespace(project_id=pid, project_revision=api.load_project(pid).revision,
                                  valid_versions=[{'id': 'version'}],
                                  dataset_summary={'image_ids': [iid]}, videos=[], pipelines=[])
        draft = adapter.validate_python({'operation': 'run_images', 'version_id': 'version', 'image_ids': [iid]})
        starts = []

        def launch(function, jid):
            job = api.get_job(jid)
            task = tasks.get_task(api, job['agent_task_id'])
            assert task.job_id == jid, 'Work was launched before durable task binding'
            starts.append(jid)

        with patch.object(lifecycle, 'artifact_resource', return_value=resource):
            if case in ('all', 'intent'):
                for value in (
                    {'operation': 'train', 'version_id': 'version', 'image_ids': [iid]},
                    {'operation': 'run_images', 'version_id': 'version', 'image_ids': [iid], 'path': 'secret'},
                    {'operation': 'run_video', 'pipeline_id': 'pipeline'},
                    {'operation': 'run_images', 'version_id': 'version', 'image_ids': []},
                ):
                    rejected(lambda value=value: adapter.validate_python(value))
                rejected(lambda: actions.resolve_action(api, context, actions.RunImages(
                    operation='run_images', version_id='missing', image_ids=[iid])))
                rejected(lambda: actions.resolve_action(api, context, actions.RunImages(
                    operation='run_images', version_id='version', image_ids=[foreign])))
                proposal = actions.resolve_action(api, context, draft)
                assert proposal.project_id == pid and proposal.context_revision == context.project_revision
                assert proposal.resource_fingerprints and proposal.expires_at > proposal.created_at
                assert not starts
                with api.db() as db:
                    assert db.execute('SELECT COUNT(*) FROM jobs').fetchone()[0] == 0
                    assert db.execute('SELECT COUNT(*) FROM agent_proposals').fetchone()[0] == 0
                print('PASS intent: strict schema, project scope, resource resolution, no dispatch or persistence')
            if case in ('all', 'execution'):
                from backend import agent_capabilities
                proposal = actions.resolve_action(api, context, draft)
                tasks.save_proposal(api, proposal)
                before = api.load_project(pid).model_dump()
                rejected(lambda: tasks.submit_task(api, pid, proposal.proposal_id, 'gate-closed'))
                with patch.object(agent_capabilities, 'require_execution_enabled'), patch.object(api.pool, 'submit', side_effect=launch):
                    task = tasks.submit_task(api, pid, proposal.proposal_id, 'same-key')
                    assert tasks.submit_task(api, pid, proposal.proposal_id, 'same-key').id == task.id
                    assert tasks.submit_task(api, pid, proposal.proposal_id, 'same-key').id == task.id
                    assert len(starts) == 1
                    assert api.load_project(pid).model_dump() == before, 'Frozen run changed current training draft'
                    assert api.get_job(task.job_id)['snapshot']['method'] == 'classifier'
                    rejected(lambda: tasks.submit_task(api, other, proposal.proposal_id, 'same-key'))
                    another = actions.resolve_action(api, context, draft)
                    tasks.save_proposal(api, another)
                    rejected(lambda: tasks.submit_task(api, pid, another.proposal_id, 'same-key'))
                    assert tasks.submit_task(api, pid, proposal.proposal_id, 'new-key').id == task.id
                    rejected(lambda: tasks.submit_task(api, pid, another.proposal_id, 'new-key'))
                    rejected(lambda: tasks.submit_task(api, pid, another.proposal_id, 'busy-key'))
                    assert len(starts) == 1
                    tasks.cancel_task(api, task.id)
                    assert api.get_job(task.job_id)['cancel_requested']
                    job = api.get_job(task.job_id)
                    job.update(status='cancelled')
                    api.put_job(job)
                    assert tasks.get_task(api, task.id).status == 'cancelled'
                    stale = actions.resolve_action(api, context, draft)
                    stale.expires_at = 0
                    tasks.save_proposal(api, stale)
                    rejected(lambda: tasks.submit_task(api, pid, stale.proposal_id, 'expired'))
                    changed = actions.resolve_action(api, context, draft)
                    tasks.save_proposal(api, changed)
                    project = api.load_project(pid)
                    project.revision += 1
                    api.store_project(pid, project)
                    rejected(lambda: tasks.submit_task(api, pid, changed.proposal_id, 'revision'))
                    assert len(starts) == 1
                    context.project_revision = project.revision
                    changed = actions.resolve_action(api, context, draft)
                    tasks.save_proposal(api, changed)
                    original = (api.ROOT/pid/f'{iid}.png').read_bytes()
                    (api.ROOT/pid/f'{iid}.png').write_bytes(original+b'changed')
                    rejected(lambda: tasks.submit_task(api, pid, changed.proposal_id, 'source-changed'))
                    (api.ROOT/pid/f'{iid}.png').write_bytes(original)
                    changed_version = {**version, 'deleted_at': 123}
                    lifecycle.save_record('versions', pid, changed_version)
                    rejected(lambda: tasks.submit_task(api, pid, changed.proposal_id, 'version-deleted'))
                    lifecycle.save_record('versions', pid, version)
                    changed = actions.resolve_action(api, context, draft)
                    tasks.save_proposal(api, changed)
                    with ThreadPoolExecutor(max_workers=3) as callers:
                        calls = list(callers.map(lambda _: tasks.submit_task(api, pid, changed.proposal_id, 'concurrent'), range(3)))
                    assert len({item.id for item in calls}) == 1 and len(starts) == 2
                    work = api.get_job(calls[0].job_id)
                    work.update(status='completed', progress=1, stage='completed')
                    api.put_job(work)
                    assert tasks.get_task(api, calls[0].id).status == 'completed'
                    tasks.cancel_task(api, calls[0].id)
                    assert not api.get_job(work['id']).get('cancel_requested')

                    unknown = actions.resolve_action(api, context, draft)
                    tasks.save_proposal(api, unknown)
                    # Simulate the transport losing the reply after a reliably bound launch.
                    original_start = lifecycle.start_version_run
                    def lost_reply(*args, **kwargs):
                        original_start(*args, **kwargs)
                        raise TimeoutError('reply lost after worker submission')
                    with patch.object(lifecycle, 'start_version_run', side_effect=lost_reply):
                        lost = tasks.submit_task(api, pid, unknown.proposal_id, 'lost-reply')
                    assert lost.status == 'running', 'Known bound work lost its live status after a response failure'
                    assert tasks.submit_task(api, pid, unknown.proposal_id, 'lost-reply').id == lost.id
                    assert len(starts) == 3
                    work = api.get_job(lost.job_id)
                    work.update(status='failed', interrupted=True, error='Restarted')
                    api.put_job(work)
                    tasks.recover_tasks(api)
                    assert tasks.get_task(api, lost.id).status == 'interrupted'
                    assert tasks.submit_task(api, pid, unknown.proposal_id, 'restart-retry').id == lost.id
                    assert len(starts) == 3

                    from backend import pipelines, realtime
                    flow = pipelines.save_pipeline(pid, pipelines.PipelineCreate.model_validate({
                        'name': 'Video fixture',
                        'nodes': [{'id': 'in', 'position': {'x': 0, 'y': 0}, 'data': {'kind': 'input'}},
                                  {'id': 'out', 'position': {'x': 1, 'y': 0}, 'data': {'kind': 'result'}}],
                        'edges': [{'id': 'edge', 'source': 'in', 'target': 'out'}]}))
                    video_path = api.ROOT/'registered-video.avi'
                    video_path.write_bytes(b'orchestration fixture: not decoded by a fake worker')
                    video = {'id': 'video', 'name': 'Registered video', 'source': 'local', 'path': str(video_path)}
                    with api.db() as db:
                        db.execute('INSERT INTO realtime_videos VALUES(?,?,?)', ('video', pid, json.dumps(video)))
                    context.pipelines = [{'id': flow['id']}]
                    context.videos = [{'id': video['id']}]
                    video_draft = actions.RunVideo(operation='run_video', pipeline_id=flow['id'], video_id=video['id'])
                    video_action = actions.resolve_action(api, context, video_draft)
                    tasks.save_proposal(api, video_action)
                    changed_flow = {**flow, 'name': 'Renamed without project revision change'}
                    with api.db() as db:
                        db.execute('UPDATE pipelines SET body=? WHERE id=?', (json.dumps(changed_flow), flow['id']))
                    rejected(lambda: tasks.submit_task(api, pid, video_action.proposal_id, 'pipeline-change'))
                    with api.db() as db:
                        db.execute('UPDATE pipelines SET body=? WHERE id=?', (json.dumps(flow), flow['id']))
                    video_path.write_bytes(b'changed video file')
                    rejected(lambda: tasks.submit_task(api, pid, video_action.proposal_id, 'video-change'))
                    video_action = actions.resolve_action(api, context, video_draft)
                    tasks.save_proposal(api, video_action)
                    video_starts = []
                    def start_video(thread):
                        sid = thread._args[0]
                        session = realtime._get(sid)
                        linked = tasks.get_task(api, session['agent_task_id'])
                        assert linked.session_id == sid
                        video_starts.append(sid)
                    with patch.object(threading.Thread, 'start', start_video):
                        video_task = tasks.submit_task(api, pid, video_action.proposal_id, 'video')
                    assert video_starts == [video_task.session_id]
                    assert tasks.submit_task(api, pid, video_action.proposal_id, 'video-retry').id == video_task.id
                    tasks.cancel_task(api, video_task.id)
                    runtime = realtime._runtimes.pop(video_task.session_id)
                    assert runtime['stop'].is_set()
                    session = realtime._get(video_task.session_id)
                    session['status'] = 'stopped'
                    realtime._save(session)
                    assert tasks.get_task(api, video_task.id).status == 'cancelled'
                    realtime._frames[video_task.session_id] = {1: b'preview'}
                    with patch.object(realtime, 'MAX_HISTORY', 0):
                        realtime._prune()
                    assert video_task.session_id not in realtime._frames, 'Durable tasks retained unlimited preview image memory'
                    assert realtime._get(video_task.session_id)['agent_task_id'] == video_task.id
                    assert len(starts) == 3
                    # Other pages/projects share the same heavy-work mutex.
                    foreign_job = lifecycle.new_job(other, 'classifier', 'inference', recipe, 'test', 1)
                    api.put_job(foreign_job)
                    available = actions.resolve_action(api, context, draft)
                    tasks.save_proposal(api, available)
                    rejected(lambda: tasks.submit_task(api, pid, available.proposal_id, 'other-project-busy'))
                    tasks.cancel_task(api, task.id)
                    assert not api.get_job(foreign_job['id']).get('cancel_requested')
                    foreign_job['status'] = 'completed'
                    api.put_job(foreign_job)

                    from fastapi.testclient import TestClient
                    client = TestClient(api.app)
                    assert client.get(f'/api/projects/{pid}/agent/tasks').status_code == 200
                    assert client.get(f'/api/agent/tasks/{task.id}').json()['job_id'] == task.job_id
                    assert client.post(f'/api/projects/{pid}/agent/tasks', json={
                        'proposal_id': proposal.proposal_id, 'idempotency_key': 'same-key'}).json()['id'] == task.id
                    assert client.post(f'/api/projects/{pid}/agent/tasks', json={
                        'proposal_id': proposal.proposal_id, 'idempotency_key': 'arbitrary', 'args': {}}).status_code == 422
                    assert client.post(f'/api/agent/tasks/{task.id}/cancel').json()['status'] == 'cancelled'
                    assert client.get(f'/api/projects/{other}/agent/tasks').json() == []

                    # Kill-point A: task durable, no bound work; pending is never replayable.
                    from backend import agent_execution
                    pending = actions.resolve_action(api, context, draft)
                    tasks.save_proposal(api, pending)
                    with patch.object(agent_execution, 'execute_action', side_effect=SystemExit('simulated crash before bind')):
                        try:
                            tasks.submit_task(api, pid, pending.proposal_id, 'crash-before-bind')
                        except SystemExit:
                            pass
                    # Kill-point B: atomic linkage exists, worker has not launched yet.
                    bound = actions.resolve_action(api, context, draft)
                    tasks.save_proposal(api, bound)
                    with patch.object(api.pool, 'submit', side_effect=SystemExit('simulated crash before launch')):
                        try:
                            tasks.submit_task(api, pid, bound.proposal_id, 'crash-before-launch')
                        except SystemExit:
                            pass
                    restart_code = '''from backend import main as api, agent_tasks as tasks
import json
with api.db() as db:
    rows = db.execute("SELECT body FROM agent_tasks WHERE status IN ('pending','running')").fetchall()
assert not rows, 'Startup left an uncertain submission replayable'
print('cold restart: all uncertain tasks interrupted')
api.pool.shutdown(wait=True)
'''
                    result = subprocess.run([sys.executable, '-c', restart_code], cwd=Path(__file__).resolve().parents[1],
                                            capture_output=True, text=True, check=True, timeout=30)
                    assert 'all uncertain tasks interrupted' in result.stdout
                    assert tasks.submit_task(api, pid, pending.proposal_id, 'crash-before-bind').status == 'interrupted'
                    assert tasks.submit_task(api, pid, bound.proposal_id, 'crash-before-launch').status == 'interrupted'
                    assert len(starts) == 3
                print('PASS execution: durable binding, three retries/one launch, proposal dedup, ownership, busy, expiry, revision, cancellation, training draft preserved')
                print('PASS resilience: disabled gate, concurrent duplicate requests, source/version/pipeline/video mutation, reply loss, restart, terminal cancellation, bound video launch/cancellation')
                print('PASS API/recovery: strict submit routes, project scoping, other-project mutex, owned cancellation, actual cold restart at both submission kill-points, zero replay')
        api.pool.shutdown(wait=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', choices=('all', 'intent', 'execution'), default='all')
    run(parser.parse_args().case)
