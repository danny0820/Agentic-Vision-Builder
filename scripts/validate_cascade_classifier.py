"""Train a classifier on actual crops from the newly trained product detector.

Crop labels are associated with known source-photo positions by IoU. No model
class labels filter training examples and missing detections never fall back to
ground-truth crops. Source train/validation/test partitions remain unchanged.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.validation_helpers import good, save, switch, wait_job
from scripts.validate_product_detector import iou


def prepare(client, args, base, report):
    import cv2
    from backend.pipelines import build_executor

    source_dir = args.source_run_dir / 'product-detector-fixtures'
    source = json.loads((source_dir / 'manifest.json').read_text())
    dataset_dir = args.run_dir / 'classifier-crops'
    dataset_dir.mkdir(exist_ok=True)
    nodes = [{'id': kind, 'position': {'x': index * 240, 'y': 80}, 'data': {
        'kind': kind, **({'artifact_id': base['product_detector_artifact'],
                         'params': {'confidence': .4}} if kind == 'detector' else {})}}
        for index, kind in enumerate(('input', 'detector', 'object_crop', 'result'))]
    flow = good(client.post(f'/api/projects/{base["project_id"]}/pipelines', json={
        'name': 'Matched classifier dataset: actual product detector crops',
        'nodes': nodes, 'edges': [{'id': f'e-{index}', 'source': a['id'], 'target': b['id']}
                                 for index, (a, b) in enumerate(zip(nodes, nodes[1:]))]}))
    executor = build_executor(base['project_id'], flow)
    rows, excluded, seen, groups = [], [], {}, {}
    try:
        executor.warmup()
        for frame_id, item in enumerate(source['samples'], 1):
            raw = (source_dir / item['image_path']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != item['sha256']:
                raise RuntimeError('Source composition changed after annotation')
            image = cv2.imread(str(source_dir / item['image_path']))
            result = executor.process(image, frame_id, timestamp=frame_id / 12, source='video')
            candidates = sorted(((iou(obj['bbox'], original['foreground_bounds']), index, j)
                                  for index, obj in enumerate(result['objects'])
                                  for j, original in enumerate(item['sources'])), reverse=True)
            matched_objects, matched_sources = set(), set()
            for overlap, index, source_index in candidates:
                if overlap < .5 or index in matched_objects or source_index in matched_sources:
                    continue
                matched_objects.add(index)
                matched_sources.add(source_index)
                obj, original = result['objects'][index], item['sources'][source_index]
                x1, y1, x2, y2 = obj['crop_bbox']
                crop = image[y1:y2, x1:x2].copy()
                digest = hashlib.sha256(str(crop.shape).encode() + crop.tobytes()).hexdigest()
                if digest in seen:
                    previous = seen[digest]
                    if previous != (item['split'], original['class_name']):
                        raise RuntimeError('A detected crop duplicates a different split or class')
                    excluded.append({'frame': item['image_path'], 'source': original['id'],
                                     'reason': 'Exact same decoded crop already present in this split'})
                    continue
                seen[digest] = (item['split'], original['class_name'])
                if groups.setdefault(original['group_id'], item['split']) != item['split']:
                    raise RuntimeError('A source-photo group crosses dataset partitions')
                relative = f'{item["split"]}/{original["class_name"]}/{frame_id:03d}-{index}.png'
                path = dataset_dir / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(path), crop):
                    raise RuntimeError('Could not persist actual detector crop')
                rows.append({'image_path': relative, 'split': item['split'],
                    'group_id': original['group_id'],
                    'target': {'classification_label': original['class_name']},
                    'source_photo_id': original['id'], 'source_photo_sha256': original['sha256'],
                    'source_composition': item['image_path'], 'source_composition_sha256': item['sha256'],
                    'detector_bbox': obj['bbox'], 'crop_bbox': obj['crop_bbox'],
                    'detector_confidence': obj['confidence'], 'association_iou': overlap,
                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'decoded_sha256': digest})
            for index, original in enumerate(item['sources']):
                if index not in matched_sources:
                    excluded.append({'frame': item['image_path'], 'source': original['id'],
                                     'reason': 'No actual detector box associated at IoU >= 0.5'})
            for index, obj in enumerate(result['objects']):
                if index not in matched_objects:
                    excluded.append({'frame': item['image_path'], 'bbox': obj['bbox'],
                                     'reason': 'Extra detection has no source-photo association'})
    finally:
        executor.close()
    manifest = {'samples': rows, 'source_manifest': str(source_dir / 'manifest.json'),
                'detector_artifact': base['product_detector_artifact'], 'pipeline_id': flow['id'],
                'license': 'CC-BY-SA-4.0', 'excluded': excluded,
                'selection': 'Actual detector confidence >= 0.4; one-to-one source-photo IoU >= 0.5; '
                             'no class-label filter; no fallback crop; exact duplicate crops removed.',
                'counts': dict(Counter(item['split'] for item in rows)),
                'class_counts': dict(Counter(item['split'] + ':' + item['target']['classification_label']
                                            for item in rows)),
                'limitation': 'Controlled compositions; physical fruit identity independence beyond '
                              'original source provenance is not guaranteed.'}
    save(dataset_dir / 'manifest.json', manifest)
    (dataset_dir / 'ATTRIBUTION.txt').write_text((source_dir / 'ATTRIBUTION.txt').read_text() +
        '\nAdditional modification: cropped by the trained product detector using '
        'the application object_crop node coordinates.\n', encoding='utf-8')
    report['dataset'] = {key: value for key, value in manifest.items() if key != 'samples'}
    save(args.run_dir / 'cascade-classifier-report.json', report)
    print('actual_crop_dataset:', json.dumps(report['dataset'], ensure_ascii=False), flush=True)


def train(client, args, base, report):
    pid = base['project_id']
    directory = args.run_dir / 'classifier-crops'
    manifest = json.loads((directory / 'manifest.json').read_text())
    for item in manifest['samples']:
        if hashlib.sha256((directory / item['image_path']).read_bytes()).hexdigest() != item['sha256']:
            raise RuntimeError('Actual detector crop changed after preparation')
    if 'artifact_id' not in report:
        rows, files = [], []
        for item in manifest['samples']:
            if item['split'] == 'test':
                continue
            rows.append({key: item[key] for key in ('image_path', 'split', 'group_id', 'target')})
            files.append(('images', ('dataset/' + item['image_path'],
                                     (directory / item['image_path']).read_bytes(), 'image/png')))
        files.insert(0, ('file', ('dataset.json', json.dumps({'samples': rows}), 'application/json')))
        imported = good(client.post(f'/api/projects/{pid}/training-datasets/classifier', files=files))
        config = {'model_path': str(REPO / 'models/efficientnet_v2_m-dc08266a.pth'),
                  'dataset_path': imported['dataset_path'], 'size': 96,
                  'epochs': 8, 'batch': 8, 'learning_rate': .0003,
                  'patience': 0, 'seed': 37, 'device': args.device}
        switch(client, pid, 'classifier', 'train', training=config)
        job = wait_job(client, good(client.post(f'/api/projects/{pid}/train', json={'method': 'classifier'})))
        artifact = next(item for item in good(client.get(f'/api/projects/{pid}/artifacts'))
                        if item['id'] == job['artifact_id'])
        report.update(artifact_id=artifact['id'], training={'job_id': job['id'], 'config': config,
                      'metadata': artifact['metadata'], 'imported': imported})
        save(args.run_dir / 'cascade-classifier-report.json', report)
    if 'version_id' not in report:
        version = good(client.post(f'/api/projects/{pid}/versions', json={
            'artifact_id': report['artifact_id'], 'name': 'Classifier matched to product detector crops',
            'recognition_only': True}))
        report['version_id'] = version['id']
        save(args.run_dir / 'cascade-classifier-report.json', report)
    uploaded = report.setdefault('test_images', {})
    expected = {}
    for item in manifest['samples']:
        if item['split'] != 'test':
            continue
        key = item['image_path']
        if key not in uploaded:
            image = good(client.post(f'/api/projects/{pid}/images', files={
                'file': ('cascade-' + Path(key).name, (directory / key).read_bytes(), 'image/png')}))
            uploaded[key] = image['id']
            save(args.run_dir / 'cascade-classifier-report.json', report)
        expected[uploaded[key]] = item['target']['classification_label']
    switch(client, pid, 'classifier', 'inference')
    batches = report.setdefault('inference_batches', [])
    ids = list(expected)
    # Bound saved traces per job instead of growing a single large polling body.
    for start in range(len(batches) * 6, len(ids), 6):
        job = wait_job(client, good(client.post(f'/api/projects/{pid}/run', json={
            'version_id': report['version_id'], 'image_ids': ids[start:start + 6]})))
        batches.append({'job_id': job['id'], 'results': job['results']})
        save(args.run_dir / 'cascade-classifier-report.json', report)
    results = [row for batch in batches for row in batch['results']]
    actual_ids = [row['image_id'] for row in results]
    ids_complete = len(actual_ids) == len(expected) and len(set(actual_ids)) == len(actual_ids) and set(actual_ids) == set(expected)
    report['inference'] = {'expected_labels': expected, 'results': results,
        'summary': {'evaluated': len(results),
                    'expected': len(expected), 'image_ids_match_expected': ids_complete,
                    'correct': sum(row['predicted_class'] == expected[row['image_id']] for row in results),
                    'minimum_confidence': min(row['confidence'] for row in results),
                    'below_0_8': sum(row['confidence'] < .8 for row in results)}}
    summary = report['inference']['summary']
    report['passed'] = ids_complete and summary['correct'] == summary['evaluated'] and summary['below_0_8'] == 0
    version = next(item for item in good(client.get(f'/api/projects/{pid}/versions'))
                   if item['id'] == report['version_id'])
    report['version_integrity'] = {key: version.get(key) for key in ('id', 'artifact_id', 'valid', 'reason')}
    if not version['valid']:
        raise RuntimeError('Matched classifier saved version did not remain valid')
    if not report['passed']:
        raise RuntimeError('Matched classifier failed held-out correctness or fixed 0.8 confidence criteria')
    base.setdefault('previous_classifier_artifact', report['previous_classifier_artifact'])
    base.setdefault('previous_classifier_validation', {
        'artifact_id': report['previous_classifier_artifact'],
        'training': base.get('training'), 'inference': base.get('inference'),
        'classifier_dataset': base.get('classifier_dataset')})
    base['classifier_artifact'] = report['artifact_id']
    base['training'] = report['training']
    base['inference'] = report['inference']
    base['classifier_dataset'] = report['dataset']
    base['cascade_classifier_report'] = str(args.run_dir / 'cascade-classifier-report.json')
    base['cascade_classifier_summary'] = summary
    save(args.run_dir / 'report.json', base)
    print('matched_classifier:', json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run-dir', type=Path, default=REPO / 'data/system-validation-20260922/supervised')
    parser.add_argument('--run-dir', type=Path, default=REPO / 'data/system-validation-20260922/supervised-cascade')
    parser.add_argument('--phase', choices=['prepare', 'train', 'all'], default='all')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    args.source_run_dir, args.run_dir = args.source_run_dir.resolve(), args.run_dir.resolve()
    if not args.run_dir.is_relative_to(REPO / 'data/system-validation-20260922') or args.run_dir == args.source_run_dir:
        parser.error('Use a separate isolated validation directory')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if not (args.run_dir / 'report.json').exists():
        shutil.copytree(args.source_run_dir / 'runtime', args.run_dir / 'runtime')
        source = json.loads((args.source_run_dir / 'report.json').read_text())
        source.update(runtime=str(args.run_dir / 'runtime'), cloned_from=str(args.source_run_dir))
        save(args.run_dir / 'report.json', source)
    if args.phase == 'all':
        for phase in ('prepare', 'train'):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--phase', phase,
                            '--source-run-dir', str(args.source_run_dir), '--run-dir', str(args.run_dir),
                            '--device', args.device], check=True)
        return
    base = json.loads((args.run_dir / 'report.json').read_text())
    report_path = args.run_dir / 'cascade-classifier-report.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else {
        'project_id': base['project_id'], 'detector_artifact': base['product_detector_artifact'],
        'previous_classifier_artifact': base['classifier_artifact'], 'started_at': time.time()}
    from scripts.launch import load_environment
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    os.environ.update(load_environment(REPO))
    if mask is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = mask
    os.environ.update(INSPECTFLOW_DATA=str(args.run_dir / 'runtime'), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    from fastapi.testclient import TestClient
    from backend import main as api
    import torch
    torch.set_num_threads(4)
    with TestClient(api.app) as client:
        try:
            if args.phase == 'prepare':
                prepare(client, args, base, report)
            else:
                train(client, args, base, report)
            report.pop('failure', None)
        except Exception as exc:
            report['failure'] = str(exc)[:2000]
            report.setdefault('failure_history', []).append({'at': time.time(), 'error': report['failure']})
            raise
        finally:
            report['updated_at'] = time.time()
            save(report_path, report)


if __name__ == '__main__':
    main()
