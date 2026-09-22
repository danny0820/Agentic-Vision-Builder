"""Train a product detector on transparent, photo-derived smoke-test fixtures.

The fixture photos have white backgrounds. Boxes are derived from deterministic
foreground connected components, never another model's predictions. These are
controlled compositions, not manually annotated industrial production images.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.validation_helpers import good, save, switch, wait_job


def prepare(args):
    import cv2
    import numpy as np

    manifest = json.loads((args.fixtures / 'manifest.json').read_text())
    output = args.run_dir / 'product-detector-fixtures'
    output.mkdir(exist_ok=True)
    rows = []
    source_groups, source_hashes = {}, {}
    for item in manifest['images']:
        raw = (args.fixtures / item['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise RuntimeError('Source fruit photograph changed')
        for table, value in ((source_groups, item['group_id']), (source_hashes, item['decoded_sha256'])):
            if table.setdefault(value, item['split']) != item['split']:
                raise RuntimeError('Source image or provenance group crosses splits')
    for split, count, seed in [('train', 48, 47), ('validation', 18, 53), ('test', 18, 59)]:
        rng = np.random.default_rng(seed)
        classes = {name: [row for row in manifest['images']
                          if row['split'] == split and row['class_name'] == name]
                   for name in ('apple', 'banana', 'orange')}
        for index in range(count):
            canvas = np.full((640, 640, 3), 255, dtype=np.uint8)
            order = rng.permutation(list(classes))
            boxes, sources = [], []
            for lane, name in enumerate(order):
                item = classes[name][index % len(classes[name])]
                photo = cv2.imread(str(args.fixtures / item['path']))
                size = int(rng.choice([128, 144, 160, 176]))
                photo = cv2.resize(photo, (size, size), interpolation=cv2.INTER_CUBIC)
                mask = (photo.min(axis=2) < 240).astype(np.uint8)
                components, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
                if components < 2:
                    raise RuntimeError(f'No foreground in {item["id"]}')
                foreground = stats[1:][np.argmax(stats[1:, cv2.CC_STAT_AREA])]
                left, top, width, height, area = (int(value) for value in foreground)
                if area < size * size * .05:
                    raise RuntimeError(f'Foreground too small in {item["id"]}')
                x = int(rng.integers(15, 625 - size))
                y = 35 + lane * 195 + int(rng.integers(-12, 13))
                canvas[y:y + size, x:x + size] = photo
                x1, y1 = x + max(0, left - 2), y + max(0, top - 2)
                x2, y2 = x + min(size, left + width + 2), y + min(size, top + height + 2)
                boxes.append({'label': 'product', 'x': x1 / 640, 'y': y1 / 640,
                              'w': (x2 - x1) / 640, 'h': (y2 - y1) / 640})
                sources.append({'id': item['id'], 'class_name': name,
                                'sha256': item['sha256'], 'group_id': item['group_id'],
                                'photo_bounds': [x, y, x + size, y + size],
                                'foreground_bounds': [x1, y1, x2, y2]})
            path = output / split / f'{index:03d}.png'
            path.parent.mkdir(exist_ok=True)
            if not cv2.imwrite(str(path), canvas):
                raise RuntimeError('Could not write composition')
            rows.append({'image_path': str(path.relative_to(output)), 'split': split,
                         'target': {'boxes': boxes}, 'sources': sources,
                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    result = {'source_manifest': str(args.fixtures / 'manifest.json'),
              'source_revision': manifest['revision'], 'license': 'CC-BY-SA-4.0',
              'source_page': manifest['source_page'],
              'annotation': 'On each resized photo, select largest 8-connected component '
                            'where min RGB < 240, bound it with 2 pixels padding clipped '
                            'to the photo, then translate into the 640x640 scene.',
              'counts': dict(Counter(row['split'] for row in rows)),
              'unique_source_counts': {split: len({source['id'] for row in rows
                  if row['split'] == split for source in row['sources']})
                  for split in ('train', 'validation', 'test')},
              'no_model_generated_annotations': True,
              'source_groups_and_content_disjoint_across_splits': True,
              'limitations': 'White-background controlled compositions; boxes automatically '
                             'derived, not human-reviewed industrial labels. Physical fruit '
                             'identity independence beyond supplied provenance is not guaranteed.',
              'samples': rows}
    save(output / 'manifest.json', result)
    (output / 'ATTRIBUTION.txt').write_text((args.fixtures / 'ATTRIBUTION.txt').read_text() +
        '\nAdditional modifications: deterministic resizes, translation and source-photo '
        'foreground bounding-box extraction; no model-generated labels.\n', encoding='utf-8')
    return result


def iou(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    a = (first[2] - first[0]) * (first[3] - first[1])
    b = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (a + b - intersection) if a + b > intersection else 0


def evaluate(results, expected):
    true_positive = false_positive = false_negative = 0
    correct_counts = 0
    minimum_confidence = 1.
    for row in results:
        truth = [[box['x'] * 640, box['y'] * 640,
                  (box['x'] + box['w']) * 640, (box['y'] + box['h']) * 640]
                 for box in expected[row['image_id']]]
        detections = sorted(row['detections'], key=lambda box: box['confidence'], reverse=True)
        correct_counts += len(detections) == len(truth)
        for detection in detections:
            scores = [iou(detection['bbox'], box) for box in truth]
            if scores and max(scores) >= .5:
                true_positive += 1
                truth.pop(scores.index(max(scores)))
                minimum_confidence = min(minimum_confidence, detection['confidence'])
            else:
                false_positive += 1
        false_negative += len(truth)
    return {'images': len(results), 'images_with_exactly_three_objects': correct_counts,
            'confidence_threshold': .4, 'matching_iou_threshold': .5,
            'true_positive': true_positive, 'false_positive': false_positive,
            'false_negative': false_negative,
            'precision': true_positive / max(1, true_positive + false_positive),
            'recall': true_positive / max(1, true_positive + false_negative),
            'minimum_matched_confidence': minimum_confidence if true_positive else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=REPO / 'data/system-validation-20260922/supervised')
    parser.add_argument('--fixtures', type=Path, default=REPO / 'data/application-smoke-fixtures')
    parser.add_argument('--phase', choices=['prepare', 'train', 'all'], default='all')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    args.run_dir, args.fixtures = args.run_dir.resolve(), args.fixtures.resolve()
    if not args.run_dir.is_relative_to(REPO / 'data/system-validation-20260922'):
        parser.error('Use an isolated validation run directory')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.phase in ('prepare', 'all'):
        prepare(args)
        if args.phase == 'prepare':
            return
    dataset_dir = args.run_dir / 'product-detector-fixtures'
    dataset = json.loads((dataset_dir / 'manifest.json').read_text())
    for item in dataset['samples']:
        if hashlib.sha256((dataset_dir / item['image_path']).read_bytes()).hexdigest() != item['sha256']:
            raise RuntimeError(f'Composition changed after annotation: {item["image_path"]}')
    base_path = args.run_dir / 'report.json'
    base = json.loads(base_path.read_text())
    pid = base['project_id']
    report_path = args.run_dir / 'product-detector-report.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else {
        'project_id': pid, 'started_at': time.time(),
        'scope': 'Controlled public-photo product detector, actual API training and held-out inference',
        'dataset': {key: value for key, value in dataset.items() if key != 'samples'}}
    report['fixture_sha256_verified'] = dict(Counter(item['split'] for item in dataset['samples']))
    from scripts.launch import load_environment
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    os.environ.update(load_environment(REPO))
    if mask is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = mask
    os.environ['INSPECTFLOW_DATA'] = str(args.run_dir / 'runtime')
    os.environ['OMP_NUM_THREADS'] = '4'
    os.environ['MKL_NUM_THREADS'] = '4'
    from fastapi.testclient import TestClient
    from backend import main as api
    with TestClient(api.app) as client:
        try:
            if 'artifact_id' not in report:
                rows, files = [], []
                for item in dataset['samples']:
                    if item['split'] == 'test':
                        continue
                    path = dataset_dir / item['image_path']
                    content = path.read_bytes()
                    if hashlib.sha256(content).hexdigest() != item['sha256']:
                        raise RuntimeError('Composition changed after annotation')
                    rows.append({key: item[key] for key in ('image_path', 'split', 'target')})
                    files.append(('images', ('dataset/' + item['image_path'], content, 'image/png')))
                files.insert(0, ('file', ('dataset.json', json.dumps({'samples': rows}), 'application/json')))
                imported = good(client.post(f'/api/projects/{pid}/training-datasets/detector', files=files))
                config = {'model_path': str(REPO / 'models/yolo26n.pt'),
                          'dataset_path': imported['dataset_path'], 'size': 640,
                          'epochs': args.epochs, 'batch': 8, 'learning_rate': .001,
                          'patience': 0, 'seed': 37, 'device': args.device}
                switch(client, pid, 'detector', 'train', training=config)
                job = wait_job(client, good(client.post(f'/api/projects/{pid}/train',
                                                       json={'method': 'detector'})), timeout=1800)
                artifact = next(item for item in good(client.get(f'/api/projects/{pid}/artifacts'))
                                if item['id'] == job['artifact_id'])
                report.update(artifact_id=artifact['id'], training={'job_id': job['id'],
                    'config': config, 'metadata': artifact['metadata'], 'imported': imported})
                save(report_path, report)
            if 'inference' not in report:
                version = good(client.post(f'/api/projects/{pid}/versions', json={
                    'artifact_id': report['artifact_id'], 'name': 'Fresh product detector: photo-derived labels',
                    'recognition_only': True, 'rules': {'confidence': .4}}))
                uploaded = report.setdefault('test_images', {})
                expected = {}
                for item in dataset['samples']:
                    if item['split'] != 'test':
                        continue
                    key = item['image_path']
                    path = dataset_dir / key
                    content = path.read_bytes()
                    if hashlib.sha256(content).hexdigest() != item['sha256']:
                        raise RuntimeError('Held-out composition changed after annotation')
                    if key not in uploaded:
                        image = good(client.post(f'/api/projects/{pid}/images', files={
                            'file': ('product-' + path.name, content, 'image/png')}))
                        uploaded[key] = image['id']
                        save(report_path, report)
                    expected[uploaded[key]] = item['target']['boxes']
                switch(client, pid, 'detector', 'inference')
                job = wait_job(client, good(client.post(f'/api/projects/{pid}/run', json={
                    'version_id': version['id'], 'image_ids': list(expected)})))
                report['inference'] = {'job_id': job['id'], 'version_id': version['id'],
                    'expected_boxes': expected, 'results': job['results'],
                    'summary': evaluate(job['results'], expected)}
                save(report_path, report)
            summary = report['inference']['summary']
            saved_version = next(item for item in good(client.get(f'/api/projects/{pid}/versions'))
                                 if item['id'] == report['inference']['version_id'])
            report['version_integrity'] = {key: saved_version.get(key) for key in
                                            ('id', 'artifact_id', 'valid', 'reason')}
            if not saved_version['valid']:
                raise RuntimeError('The product detector version did not remain valid')
            report['passed'] = (summary['precision'] >= .95 and summary['recall'] >= .95
                                and summary['images_with_exactly_three_objects'] == summary['images'])
            report.pop('failure', None)
            if not report['passed']:
                raise RuntimeError('The held-out product detector did not meet the declared smoke criteria; see report')
            base = json.loads(base_path.read_text())
            base['product_detector_artifact'] = report['artifact_id']
            base['product_detector_report'] = str(report_path)
            base['product_detector_summary'] = summary
            save(base_path, base)
        except Exception as exc:
            report['failure'] = str(exc)[:2000]
            report.setdefault('failure_history', []).append({'at': time.time(), 'error': str(exc)[:2000]})
            raise
        finally:
            report['updated_at'] = time.time()
            save(report_path, report)
    print('product_detector:', json.dumps({'artifact_id': report['artifact_id'],
        'passed': report['passed'], 'summary': report['inference']['summary']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
