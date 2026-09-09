"""Exercise installed weights through upload, execution, result images, and evaluation.

Run from the repository root: python -m scripts.smoke_models
Uses temporary data only. Missing DINO access is reported, never simulated.
"""
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.request


def main():
    root = Path(__file__).resolve().parents[1]
    for line in (root / '.env').read_text(encoding='utf-8').splitlines():
        if line.strip() and not line.startswith('#') and '=' in line:
            key, value = line.split('=', 1)
            os.environ[key.strip()] = value.strip().strip('\"\'')
    os.environ['INSPECTFLOW_DATA'] = tempfile.mkdtemp(prefix='inspectflow-real-models-')
    from fastapi.testclient import TestClient
    from backend.main import app
    with urllib.request.urlopen('https://raw.githubusercontent.com/ultralytics/assets/main/im/bus.jpg', timeout=30) as response:
        photo = response.read()
    client = TestClient(app)
    results = {}
    for kind in ('classifier', 'detector', 'dinov3'):
        if kind == 'dinov3' and not os.getenv('DINO_MODEL_PATH'):
            results[kind] = {'status': 'blocked', 'reason': 'Official weights require approved Hugging Face access'}
            continue
        verify = client.post(f'/api/models/{kind}/verify')
        assert verify.status_code == 200, verify.text
        project = client.post('/api/projects', json={'name': f'Smoke {kind}'}).json()
        pid = project['id']
        upload = client.post(f'/api/projects/{pid}/images', files={'file': ('bus.jpg', photo, 'image/jpeg')})
        assert upload.status_code == 200, upload.text
        project = client.get(f'/api/projects/{pid}').json()
        project['workflow'] = client.get(f'/api/templates/{kind}').json()
        iid = project['images'][0]['id']
        if kind == 'dinov3':
            annotation = client.put(f'/api/projects/{pid}/images/{iid}', json={
                'label': 'OK', 'split': 'reference', 'group': '', 'boxes': []})
            assert annotation.status_code == 200, annotation.text
            refreshed = client.get(f'/api/projects/{pid}').json()
            project['revision'] = refreshed['revision']
            project['golden_id'] = iid
        saved = client.put(f'/api/projects/{pid}', json=project)
        assert saved.status_code == 200, saved.text
        body = {'split': 'calibration'} if kind != 'dinov3' else {'target_id': project['workflow']['nodes'][-1]['id'], 'image_id': iid}
        start = client.post(f'/api/projects/{pid}/run', json=body)
        assert start.status_code == 200, start.text
        jid = start.json()['id']
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            job = client.get(f'/api/jobs/{jid}').json()
            if job['status'] not in ('running', 'queued'):
                break
            time.sleep(.1)
        assert job['status'] == 'completed', job
        result = job['results'][0]
        assert not result.get('error'), result
        assert client.get(result['overlay']).status_code == 200
        if kind != 'dinov3':
            assert result['decision'] == 'UNSCORED'
            report = client.post(f'/api/jobs/{jid}/evaluate', json={'threshold': .1, 'min_area': 30})
            assert report.status_code == 200, report.text
        if kind == 'detector':
            assert result['detections'], 'Official bus photo should have detected objects'
        results[kind] = {'status': 'passed', 'decision': result['decision'],
                         'class': result.get('predicted_class'), 'detections': len(result.get('detections', [])),
                         'steps': len(result['traces']), 'ms': result['ms']}
    print(json.dumps(results, indent=2))
    return 1 if any(r['status'] != 'passed' for r in results.values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
