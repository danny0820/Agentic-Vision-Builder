"""Train real supervised models and exercise versioned inference in isolated data.

This is an opt-in integration check, not a model accuracy benchmark. It never
calls an external Agent, edits the live database, or downloads model weights.
Download the small official COCO8 archive before running (see dataset report).
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.validation_helpers import good, save, switch, wait_job

COCO8_URL = 'https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip'
COCO8_SHA256 = '54c67fe9ef88313e021ec0e92b73c200167bb0a86633e8df8658d832cca828c9'
DETECTOR_TEST_IMAGES = {
    'bus.jpg': 'c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63',
    'zidane.jpg': '16d73869e3267a7d4ed00de8e860833bd1657c1b252e94c0c348277adc7b6edb',
}


def models(client, args, report, manifest):
    pid = report['project_id']
    if 'classifier_artifact' not in report:
        # Exercise the same multipart importer used by the Train page.
        rows, uploads = [], []
        for item in manifest['images']:
            if item['split'] not in ('train', 'validation') or item.get('classifier_unavailable'):
                continue
            relative = 'images/' + item['sha256'] + '.jpg'
            rows.append({'image_path': relative, 'split': item['split'],
                         'group_id': item['group_id'],
                         'target': {'classification_label': item['class_name']}})
            uploads.append(('images', ('dataset/' + relative,
                            (args.fixtures / item.get('classifier_path', item['path'])).read_bytes(), 'image/jpeg')))
        uploads.insert(0, ('file', ('dataset.json', json.dumps({'samples': rows}), 'application/json')))
        imported = good(client.post(f'/api/projects/{pid}/training-datasets/classifier', files=uploads))
        config = {'model_path': str(REPO / 'models/efficientnet_v2_s-dd5fe13b.pth'),
                  'dataset_path': imported['dataset_path'], 'size': 96,
                  'epochs': args.epochs, 'batch': 8, 'learning_rate': .0003,
                  'patience': 0, 'seed': 37, 'device': args.device}
        switch(client, pid, 'classifier', 'train', training=config)
        job = wait_job(client, good(client.post(f'/api/projects/{pid}/train',
                                               json={'method': 'classifier'})))
        artifacts = good(client.get(f'/api/projects/{pid}/artifacts'))
        artifact = next(item for item in artifacts if item['id'] == job['artifact_id'])
        report.update(classifier_artifact=artifact['id'], training={
            'job_id': job['id'], 'config': config, 'metadata': artifact['metadata'],
            'imported_images': imported['image_count']})
        save(args.run_dir / 'report.json', report)
    if 'inference' not in report:
        version = good(client.post(f'/api/projects/{pid}/versions', json={
            'artifact_id': report['classifier_artifact'], 'name': 'Tiny fruit smoke',
            'recognition_only': True}))
        ids, labels = [], {}
        uploaded = report.setdefault('inference_images', {})
        for item in manifest['images']:
            if item['split'] != 'test' or item.get('classifier_unavailable'):
                continue
            if item['id'] not in uploaded:
                image = good(client.post(f'/api/projects/{pid}/images', files={
                    'file': (item['sha256'] + '.jpg', (args.fixtures / item.get('classifier_path', item['path'])).read_bytes(), 'image/jpeg')}))
                uploaded[item['id']] = image['id']
                save(args.run_dir / 'report.json', report)
            ids.append(uploaded[item['id']])
            labels[uploaded[item['id']]] = item['class_name']
        switch(client, pid, 'classifier', 'inference')
        job = wait_job(client, good(client.post(f'/api/projects/{pid}/run', json={
            'version_id': version['id'], 'image_ids': ids})))
        report['inference'] = {'version_id': version['id'], 'job_id': job['id'],
                               'expected_labels': labels, 'results': job['results']}
        save(args.run_dir / 'report.json', report)
    if 'detector_artifact' not in report:
        switch(client, pid, 'detector', 'train', training={'size': 640, 'device': 'cpu'})
        artifact = good(client.post(f'/api/projects/{pid}/import-model', json={
            'method': 'detector', 'model_path': str(REPO / 'models/yolo26n.pt')}))
        report['detector_artifact'] = artifact['id']
        report['detector_classes'] = artifact['metadata']['class_names']
        save(args.run_dir / 'report.json', report)


def verify_fruits(fixtures, manifest):
    groups = {}
    decoded = {}
    counts = Counter()
    for item in manifest['images']:
        source = fixtures / item['path']
        if hashlib.sha256(source.read_bytes()).hexdigest() != item['sha256']:
            raise RuntimeError(f'Public source image changed: {item["id"]}')
        if item.get('classifier_unavailable'):
            continue
        crop = fixtures / item['classifier_path']
        if hashlib.sha256(crop.read_bytes()).hexdigest() != item['classifier_sha256']:
            raise RuntimeError(f'Classifier crop changed: {item["id"]}')
        split = item['split']
        if groups.setdefault(item['group_id'], split) != split:
            raise RuntimeError('Fruit source group leaks across splits')
        if decoded.setdefault(item['classifier_decoded_sha256'], split) != split:
            raise RuntimeError('Fruit crop content leaks across splits')
        counts[split] += 1
    return {
        'source': manifest['source_page'], 'revision': manifest['revision'],
        'license': manifest['license'], 'accepted_crops': dict(counts),
        'excluded_images': [item['id'] for item in manifest['images']
                            if item.get('classifier_unavailable')],
        'sha256_verified': True, 'group_and_content_splits_disjoint': True,
        'limitation': 'Physical fruit identity independence is not guaranteed; '
                      'test scoring is conditional on successful upstream detection.',
    }


def coco8_rows(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != COCO8_SHA256:
        raise RuntimeError('COCO8 archive does not match the recorded official download')
    with zipfile.ZipFile(archive) as source:
        names = source.namelist()
        rows = []
        for name in sorted(names):
            if not name.startswith('coco8/images/') or not name.endswith('.jpg'):
                continue
            split, filename = name.split('/')[-2:]
            label = f'coco8/labels/{split}/{Path(filename).stem}.txt'
            original = source.read(label).decode('utf-8')
            # Preserve all human-annotated boxes and the official split. A
            # generic object task keeps class coverage on both sides; original
            # COCO8 train/val do not have the same class inventory.
            generic = '\n'.join('0 ' + line.split(' ', 1)[1]
                                for line in original.splitlines() if line.strip())
            rows.append({'name': filename, 'split': split,
                         'image': source.read(name), 'labels': generic,
                         'original_labels': original})
        return rows, source.read('coco8/LICENSE').decode('utf-8')


def detector(client, args, report):
    pid = report['project_id']
    if args.retrain_detector and 'trained_detector_artifact' in report:
        report.setdefault('detector_attempts', []).append({key: report.pop(key) for key in
            ('trained_detector_artifact', 'detector_training', 'detector_inference') if key in report})
        report['detector_artifact'] = report['imported_detector_artifact']
        save(args.run_dir / 'report.json', report)
    archive = args.run_dir / 'fixtures/coco8.zip'
    rows, license_text = coco8_rows(archive)
    (archive.parent / 'LICENSE-COCO8.txt').write_text(license_text, encoding='utf-8')
    evidence = {
        'source': COCO8_URL, 'documentation': 'https://docs.ultralytics.com/datasets/detect/coco8/',
        'archive_sha256': COCO8_SHA256, 'bytes': archive.stat().st_size,
        'split': dict(Counter(row['split'] for row in rows)),
        'relabeling': 'All official box categories collapse to object; coordinates unchanged.',
        'license_notice': 'Bundled AGPL-3.0 notice retained. Original COCO/Flickr photos '
                          'may have their own image-specific terms.',
        'limitation': 'COCO8 comes from COCO train2017 and overlaps pretrained YOLO data. '
                      'Validation below is execution evidence, not independent accuracy.',
        'images': [{'filename': row['name'], 'split': row['split'],
                    'sha256': hashlib.sha256(row['image']).hexdigest(),
                    'original_labels': row['original_labels']}
                   for row in rows],
    }
    report['detector_dataset'] = evidence
    save(args.run_dir / 'coco8-source-manifest.json', evidence)
    if 'trained_detector_artifact' not in report:
        files = []
        for row in rows:
            key = row['split'] + '/' + row['name']
            files.append(('images', ('images/' + key, row['image'], 'image/jpeg')))
            files.append(('labels', ('labels/' + str(Path(key).with_suffix('.txt')),
                                     row['labels'], 'text/plain')))
        imported = good(client.post(f'/api/projects/{pid}/training-datasets/detector',
            data={'format': 'yolo_folders', 'class_names': json.dumps({'0': 'object'}),
                  'train_ratio': '.5', 'seed': '37'}, files=files))
        config = {'model_path': str(REPO / 'models/yolo26n.pt'),
                  'dataset_path': imported['dataset_path'], 'size': 320,
                  'epochs': args.detector_epochs, 'batch': 4, 'learning_rate': .001,
                  'patience': 0, 'seed': 37, 'device': args.device}
        switch(client, pid, 'detector', 'train', training=config)
        job = wait_job(client, good(client.post(f'/api/projects/{pid}/train',
                                               json={'method': 'detector'})))
        artifact = next(item for item in good(client.get(f'/api/projects/{pid}/artifacts'))
                        if item['id'] == job['artifact_id'])
        report['trained_detector_artifact'] = artifact['id']
        report['detector_artifact'] = artifact['id']
        report['detector_training'] = {'job_id': job['id'], 'config': config,
                                       'metadata': artifact['metadata'], 'imported': imported}
        save(args.run_dir / 'report.json', report)
    if 'detector_inference' not in report:
        version = good(client.post(f'/api/projects/{pid}/versions', json={
            'artifact_id': report['trained_detector_artifact'], 'name': 'Fresh COCO8 object detector',
            'recognition_only': True}))
        ids, expected = [], {}
        uploaded_images = report.setdefault('detector_test_images', {})
        for attempt in report.get('detector_attempts', []):
            for image_id, item in attempt.get('detector_inference', {}).get('expected', {}).items():
                uploaded_images.setdefault(item['filename'], image_id)
        for filename, digest in DETECTOR_TEST_IMAGES.items():
            image = (archive.parent / filename).read_bytes()
            if hashlib.sha256(image).hexdigest() != digest:
                raise RuntimeError(f'Official inference fixture changed: {filename}')
            if filename not in uploaded_images:
                uploaded = good(client.post(f'/api/projects/{pid}/images', files={
                    'file': (filename, image, 'image/jpeg')}))
                uploaded_images[filename] = uploaded['id']
                save(args.run_dir / 'report.json', report)
            image_id = uploaded_images[filename]
            ids.append(image_id)
            expected[image_id] = {
                'filename': filename, 'sha256': digest,
                'source': f'https://raw.githubusercontent.com/ultralytics/assets/main/im/{filename}',
                'scope': 'Disjoint from fresh train/validation; no independent box annotations.',
            }
        switch(client, pid, 'detector', 'inference')
        job = wait_job(client, good(client.post(f'/api/projects/{pid}/run', json={
            'version_id': version['id'], 'image_ids': ids})))
        report['detector_inference'] = {'version_id': version['id'], 'job_id': job['id'],
                                        'expected': expected, 'results': job['results']}
        save(args.run_dir / 'report.json', report)
    result = report['detector_inference']
    result['summary'] = {
        'evaluated': len(result['results']),
        'images_with_detections': sum(bool(row.get('detections')) for row in result['results']),
        'detections_at_saved_threshold': sum(len(row.get('detections', [])) for row in result['results']),
        'maximum_raw_confidence': max((box['confidence'] for row in result['results']
                                       for box in row.get('raw_detections', [])), default=0),
        'independent_annotation_accuracy': 'not measured; test photos have no box annotations',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures', type=Path, default=REPO / 'data/application-smoke-fixtures')
    parser.add_argument('--run-dir', type=Path, default=REPO / 'data/system-validation-20260922/supervised')
    parser.add_argument('--phase', choices=['classifier', 'detector', 'all'], default='all')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--detector-epochs', type=int, default=30)
    parser.add_argument('--retrain-detector', action='store_true',
                        help='Record the previous attempt and train a new detector with fixed settings')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    args.fixtures, args.run_dir = args.fixtures.resolve(), args.run_dir.resolve()
    if not args.run_dir.is_relative_to(REPO / 'data/system-validation-20260922'):
        parser.error('--run-dir must be under ignored data/system-validation-20260922')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == 'all':
        # The application's deliberate idle-GPU policy excludes devices with
        # cached inference models. Separate phases release this test process's
        # classifier CUDA context before asking the API to train a detector.
        for phase in ('classifier', 'detector'):
            command = [sys.executable, str(Path(__file__).resolve()),
                       '--phase', phase, '--fixtures', str(args.fixtures),
                       '--run-dir', str(args.run_dir), '--device', args.device,
                       '--epochs', str(args.epochs),
                       '--detector-epochs', str(args.detector_epochs)]
            if phase == 'detector' and args.retrain_detector:
                command.append('--retrain-detector')
            subprocess.run(command, check=True)
        return
    from scripts.launch import load_environment
    gpu_mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    os.environ.update(load_environment(REPO))
    if gpu_mask is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu_mask
    os.environ['INSPECTFLOW_DATA'] = str(args.run_dir / 'runtime')
    os.environ['OMP_NUM_THREADS'] = '4'
    os.environ['MKL_NUM_THREADS'] = '4'
    from fastapi.testclient import TestClient
    from backend import main as api
    manifest = json.loads((args.fixtures / 'manifest.json').read_text())
    report_path = args.run_dir / 'report.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else {
        'scope': 'Fresh API training, immutable model versions and real inference; no Agent calls',
        'started_at': time.time(), 'runtime': str(args.run_dir / 'runtime')}
    report['classifier_dataset'] = verify_fruits(args.fixtures, manifest)
    model_sources = json.loads((REPO / 'models/sources.json').read_text())
    report['initial_weights'] = {}
    for filename in ('efficientnet_v2_s-dd5fe13b.pth', 'yolo26n.pt'):
        digest = hashlib.sha256((REPO / 'models' / filename).read_bytes()).hexdigest()
        if digest != model_sources[filename]['sha256']:
            raise RuntimeError(f'Initial weights changed: {filename}')
        report['initial_weights'][filename] = {**model_sources[filename], 'sha256_verified': True}
    with TestClient(api.app) as client:
        if 'project_id' not in report:
            report['project_id'] = good(client.post('/api/projects', json={
                'name': 'Complete system validation: fresh supervised models'}))['id']
            save(report_path, report)
        try:
            if args.phase in ('classifier', 'all'):
                models(client, args, report, manifest)
                report.setdefault('imported_detector_artifact', report['detector_artifact'])
                report.setdefault('imported_detector_classes', report['detector_classes'])
                inference = report['inference']
                inference['summary'] = {
                    'evaluated': len(inference['results']),
                    'correct': sum(row.get('predicted_class') == inference['expected_labels'][row['image_id']]
                                   for row in inference['results']),
                    'minimum_confidence': min(row.get('confidence', 0) for row in inference['results']),
                }
                save(report_path, report)
                print('classifier_ready:', json.dumps({key: report[key] for key in
                    ('project_id', 'classifier_artifact', 'imported_detector_artifact', 'runtime')}, ensure_ascii=False), flush=True)
            if args.phase in ('detector', 'all'):
                detector(client, args, report)
            versions = good(client.get(f'/api/projects/{report["project_id"]}/versions'))
            report['version_integrity'] = [{key: item.get(key) for key in
                ('id', 'method', 'artifact_id', 'valid', 'reason')} for item in versions]
            if not versions or any(not item['valid'] for item in versions):
                raise RuntimeError('A saved inference version did not remain valid')
            report.pop('failure', None)
        except Exception as exc:
            report['failure'] = str(exc)[:2000]
            report.setdefault('failure_history', []).append({
                'at': time.time(), 'phase': args.phase, 'error': report['failure']})
            raise
        finally:
            report['updated_at'] = time.time()
            save(report_path, report)
    print('report:', report_path, flush=True)


if __name__ == '__main__':
    main()
