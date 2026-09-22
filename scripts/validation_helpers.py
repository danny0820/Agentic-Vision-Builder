"""Shared API helpers for the current isolated validation scripts."""

import copy
import json
import time


def good(response):
    if response.status_code != 200:
        raise RuntimeError(f'{response.request.url.path}: {response.status_code} {response.text[:2000]}')
    return response.json()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def switch(client, pid, method, mode, **changes):
    current = good(client.get(f'/api/projects/{pid}'))
    current.update(copy.deepcopy(current['workspaces'].get(f'{method}:{mode}', {})))
    if 'training' in changes:
        changes['training'] = {**current.get('training', {}), **changes['training']}
    current.update(method=method, mode=mode, **changes)
    return good(client.put(f'/api/projects/{pid}', json=current))


def wait_job(client, job, timeout=1200):
    deadline, previous = time.monotonic() + timeout, None
    while job['status'] in ('queued', 'running'):
        status = (job['status'], job.get('stage'), job.get('progress'))
        if status != previous:
            print('job:', status, flush=True)
            previous = status
        if time.monotonic() > deadline:
            good(client.post(f'/api/jobs/{job["id"]}/cancel'))
            raise RuntimeError('Training/inference exceeded smoke timeout; cancellation requested')
        time.sleep(.5)
        job = good(client.get(f'/api/jobs/{job["id"]}'))
    if job['status'] != 'completed' or any(row.get('error') for row in job.get('results', [])):
        raise RuntimeError(f'Job failed: {job.get("error") or job.get("results")}')
    return job
