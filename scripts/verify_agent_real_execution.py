"""Exercise shared image/video engines with trusted existing model fixtures.

Clone the specified project and SQLite database into a new isolated directory.
This does not enable the Agent capability gate or submit Agent task cards.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-data', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--env-project', type=Path, required=True)
    parser.add_argument('--project-id', required=True)
    parser.add_argument('--version-id', required=True)
    parser.add_argument('--pipeline-id', required=True)
    parser.add_argument('--video-id', required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    source, destination = args.source_data.resolve(), args.data.resolve()
    if destination.exists() or destination == source or destination.is_relative_to(source):
        raise SystemExit('Use a new isolated data directory outside the source data directory')
    destination.mkdir(parents=True)
    with sqlite3.connect((source/'inspectflow.sqlite').as_uri()+'?mode=ro', uri=True) as original:
        with sqlite3.connect(destination/'inspectflow.sqlite') as clone:
            original.backup(clone)
    shutil.copytree(source/args.project_id, destination/args.project_id)
    from scripts.launch import load_environment
    os.environ.update(load_environment(args.env_project.resolve()))
    os.environ['INSPECTFLOW_DATA'] = str(destination)
    from backend import main as api, lifecycle, realtime, pipelines
    from backend.agent_capabilities import capability_status

    report = {'data_root': str(destination), 'project_id': args.project_id,
              'version_id': args.version_id, 'pipeline_id': args.pipeline_id, 'video_id': args.video_id,
              'scope': 'Real saved-model inference through shared services; task submission separately verified by coordination fixtures.',
              'started_at': time.time(), 'gate_enabled': capability_status(api)['execution_enabled']}
    job = session = None
    try:
        pid = args.project_id
        project = api.load_project(pid)
        images = project.image_sets.test[:]
        if not images:
            raise ValueError('The fixture has no selected test images')
        training = lifecycle.workspace_project(project, project.method, 'train')
        training.revision += 1
        api.store_project(pid, training)
        before = api.load_project(pid).model_dump()
        job = lifecycle.start_version_run(pid, args.version_id, images)
        deadline = time.monotonic()+300
        while job['status'] in ('queued', 'running') and time.monotonic() < deadline:
            time.sleep(.1)
            job = api.get_job(job['id'])
        report['images'] = {'job_id': job['id'], 'status': job['status'], 'processed': job['progress'],
                            'total': job['total'], 'failed': sum(bool(item.get('error')) for item in job['results']),
                            'error': job.get('error'), 'errors': [item.get('error') for item in job['results'] if item.get('error')][:5],
                            'original_page_job_id': lifecycle.job_status(job['id'])['id'],
                            'training_draft_preserved': api.load_project(pid).model_dump() == before}
        assert job['status'] == 'completed', report['images']
        assert report['images']['failed'] == 0, report['images']
        assert job['progress'] == len(images), report['images']
        assert report['images']['training_draft_preserved'], 'Testing changed the editor training draft'
        pipelines.validate_pipeline(pid, pipelines.get_pipeline(pid, args.pipeline_id))
        session = realtime.start_session_work(pid, realtime.StartRequest(
            pipeline_id=args.pipeline_id, source=realtime.Source(kind='video', video_id=args.video_id)))
        deadline = time.monotonic()+300
        while session['status'] in realtime.ACTIVE and time.monotonic() < deadline:
            time.sleep(.1)
            session = realtime.get_session(session['id'])
        report['video'] = {'session_id': session['id'], 'status': session['status'],
                           'processed_frames': session['processed_frames'], 'captured_frames': session['captured_frames'],
                           'error': session.get('error'), 'original_page_session_id': realtime.get_session(session['id'])['id'],
                           'training_draft_preserved': api.load_project(pid).model_dump() == before}
        assert session['status'] == 'completed', report['video']
        assert session['processed_frames'] > 0, report['video']
        assert report['video']['training_draft_preserved'], 'Video testing changed the editor training draft'
        report['passed'] = True
    except Exception as exc:
        report['passed'] = False
        report['error'] = str(exc)
    finally:
        if job and api.get_job(job['id'])['status'] in ('queued', 'running'):
            lifecycle.cancel(job['id'])
        if session and realtime.get_session(session['id'])['status'] in realtime.ACTIVE:
            realtime.stop_session(session['id'])
        realtime.shutdown()
        api.pool.shutdown(wait=True)
        report['finished_at'] = time.time()
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=True))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
