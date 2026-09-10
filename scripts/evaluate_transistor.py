"""Real DINO evaluation through the local API with a fixed, disjoint custom split.

Uses the manifest from validate_transistor.py. Creates a new project; never edits
the original validation project. Threshold selection uses calibration data only.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import random
import sys
import time

import cv2
import httpx
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from backend.vision import decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--dataset', type=Path, default=REPO / 'transistor')
    parser.add_argument('--data-root', type=Path, default=REPO / 'data')
    args = parser.parse_args()
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    output = REPO / 'outputs' / f'transistor-dino-{stamp}'
    output.mkdir(parents=True)
    records = json.loads(args.manifest.read_text(encoding='utf-8'))
    records = [r for r in records if r['annotation']['split'] != 'train']
    for category in ['bent_lead', 'cut_lead', 'damaged_case', 'misplaced']:
        subset = sorted([r for r in records if r['source'].startswith(f'test/{category}/')], key=lambda r: r['source'])
        random.Random(20260910).shuffle(subset)
        for r in subset[:3]:
            r['annotation']['split'] = 'calibration'
    counts = Counter(r['annotation']['split'] for r in records)
    assert counts == {'reference': 1, 'calibration': 54, 'test': 88}
    report = {'status': 'running', 'protocol': 'custom_disjoint_split_not_official_benchmark',
              'seed': 20260910, 'counts': dict(counts), 'min_area': 30, 'size': 256,
              'roi': 'full image', 'alignment': False, 'tuning': 'calibration only; maximum balanced accuracy; ties prefer recall then higher threshold',
              'conversion': json.loads((REPO / 'models/dinov3-vits16-local/conversion.json').read_text())}
    (output / 'split.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    client = httpx.Client(base_url='http://127.0.0.1:8000', timeout=180)

    def api(method, path, **kwargs):
        response = client.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()

    def run(body):
        job = api('POST', base + '/run', json=body)
        deadline = time.monotonic() + 1800
        last = -1
        while job['status'] in ('queued', 'running'):
            if job['progress'] // 10 != last:
                print(f'{body}: {job["progress"]}/{job["total"]}', flush=True)
                last = job['progress'] // 10
            if time.monotonic() > deadline:
                api('POST', '/api/jobs/' + job['id'] + '/cancel')
                raise TimeoutError('Inference exceeded 30 minutes')
            time.sleep(.5)
            job = api('GET', '/api/jobs/' + job['id'])
        if job['status'] != 'completed' or any(r.get('error') for r in job['results']):
            raise RuntimeError(json.dumps(job, ensure_ascii=False))
        return job

    try:
        report['model_status'] = api('POST', '/api/models/dinov3/verify')
        project = api('POST', '/api/projects', json={'name': f'Transistor DINO 實測 {stamp}'})
        pid = project['id']
        base = '/api/projects/' + pid
        report['project_id'] = pid
        report['project_name'] = project['name']
        print(f'Project {pid}; importing 143 images', flush=True)
        for i, record in enumerate(records):
            with (args.dataset / record['source']).open('rb') as file:
                record['image_id'] = api('POST', base + '/images', files={'file': (record['source'].replace('/', '__'), file, 'image/png')})['id']
            api('PUT', base + '/images/' + record['image_id'], json=record['annotation'])
            if (i+1) % 30 == 0:
                print(f'Imported {i+1}/143', flush=True)
        (output / 'split.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
        project = api('GET', base)
        project['golden_id'] = next(r['image_id'] for r in records if r['annotation']['split'] == 'reference')
        project = api('PUT', base, json=project)
        calibration = run({'split': 'calibration'})
        (output / 'calibration-job.json').write_text(json.dumps(calibration, ensure_ascii=False, indent=2), encoding='utf-8')
        critical = []
        print('Selecting threshold from 54 calibration images only', flush=True)
        for item in calibration['results']:
            score = np.load(args.data_root / pid / calibration['id'] / (item['image_id'] + '.npy'), allow_pickle=False)
            low, high = 0., 1.
            for _ in range(17):
                mid = (low+high)/2
                if decision(score, mid, 30)[0]['decision'] == 'NG':
                    low = mid
                else:
                    high = mid
            critical.append({'image_id': item['image_id'], 'actual': item['actual'], 'critical_threshold': (low+high)/2})
        values = sorted({r['critical_threshold'] for r in critical})
        candidates = [0., 1.] + [(a+b)/2 for a,b in zip(values, values[1:])]
        def objective(t):
            tp = sum(r['actual'] == 'NG' and r['critical_threshold'] > t for r in critical)
            tn = sum(r['actual'] == 'OK' and r['critical_threshold'] <= t for r in critical)
            return ((tp/12+tn/42)/2, tp/12, t)
        threshold = max(candidates, key=objective)
        report['threshold'] = threshold
        params = {'threshold': threshold, 'min_area': 30}
        calibrated = api('POST', '/api/jobs/' + calibration['id'] + '/evaluate', json=params)
        expected_ba = objective(threshold)[0]
        c = calibrated['counts']
        assert abs(((1-c['missed']/12)+(1-c['false_positive']/42))/2 - expected_ba) < 1e-9
        api('POST', '/api/jobs/' + calibration['id'] + '/calibrate', json=params)
        report['calibration'] = calibrated['counts']
        report['calibration_balanced_accuracy'] = expected_ba
        report['calibration_critical_scores'] = critical
        print(f'Frozen threshold {threshold:.6f}; calibration {c}', flush=True)
        test = run({'split': 'test'})
        evaluated = api('POST', '/api/jobs/' + test['id'] + '/evaluate', json=params)
        report['test_job_id'] = test['id']
        report['test'] = evaluated['counts']
        lookup = {r['image_id']: r for r in records}
        details = []
        for result in evaluated['results']:
            r = lookup[result['image_id']]
            category = Path(r['source']).parent.name
            detail = {**result, 'source': r['source'], 'category': category}
            if category != 'good':
                score = np.load(args.data_root / pid / test['id'] / (r['image_id'] + '.npy'), allow_pickle=False)
                predicted = decision(score, threshold, 30)[1].astype(bool)
                truth = cv2.imread(str(args.dataset / 'ground_truth' / category / (Path(r['source']).stem + '_mask.png')), cv2.IMREAD_GRAYSCALE) > 0
                intersection = int((predicted & truth).sum())
                union = int((predicted | truth).sum())
                detail['mask_iou'] = intersection/union
                detail['mask_dice'] = 2*intersection/(int(predicted.sum())+int(truth.sum()))
            details.append(detail)
        report['per_category'] = {cat: {'total': sum(r['category'] == cat for r in details),
                                      'predicted_NG': sum(r['category'] == cat and r['decision'] == 'NG' for r in details)}
                                  for cat in ['good', 'bent_lead', 'cut_lead', 'damaged_case', 'misplaced']}
        c = report['test']
        report['recall'] = 1-c['missed']/c['defect']
        report['specificity'] = 1-c['false_positive']/c['normal']
        report['accuracy'] = (c['normal']+c['defect']-c['missed']-c['false_positive'])/88
        report['balanced_accuracy'] = (report['recall']+report['specificity'])/2
        report['mean_defect_mask_iou'] = float(np.mean([r['mask_iou'] for r in details if 'mask_iou' in r]))
        report['mean_inference_ms'] = float(np.mean([r['ms'] for r in details]))
        report['results'] = details
        report['status'] = 'completed'
        print(json.dumps({k: report[k] for k in ['test', 'per_category', 'recall', 'specificity', 'balanced_accuracy', 'mean_defect_mask_iou', 'mean_inference_ms']}, ensure_ascii=False, indent=2), flush=True)
    except Exception as exc:
        report.update(status='failed', error=str(exc)[:2000])
        raise
    finally:
        (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print('Report: ' + str(output / 'report.json'), flush=True)
        client.close()


if __name__ == '__main__':
    main()
