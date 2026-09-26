"""Run isolated dataset/video regression checks; no models or credentials needed."""
import json
import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def png(value):
    ok, content = cv2.imencode('.png', value)
    assert ok
    return content.tobytes()


def main():
    with tempfile.TemporaryDirectory(prefix='inspectflow-input-check-') as location:
        root = Path(location)
        os.environ['INSPECTFLOW_DATA'] = str(root / 'api')
        from fastapi.testclient import TestClient
        from backend import main as api
        from backend.flow_data import external_training_samples
        from backend.training_data import prepare_dataset

        results = []

        def check(name, action):
            try:
                action()
            except Exception as exc:
                results.append({'check': name, 'passed': False,
                                'error': f'{type(exc).__name__}: {exc}'})
            else:
                results.append({'check': name, 'passed': True})

        def resized_collision():
            samples = []
            for label, low in [('part_a', 0), ('part_b', 80)]:
                for split, phase in [('train', 0), ('validation', 1)]:
                    image = np.empty((128, 128, 3), np.uint8)
                    image[:, phase::2] = low
                    image[:, 1 - phase::2] = low + 40
                    path = root / f'{label}-{split}.png'
                    path.write_bytes(png(image))
                    samples.append({'image_path': str(path), 'split': split,
                                    'target': {'classification_label': label}})
            try:
                prepare_dataset('classifier', samples, root / 'collision', {'size': 64})
            except ValueError as exc:
                assert 'part_a-train.png' in str(exc) and 'part_a-validation.png' in str(exc), str(exc)
                assert not (root / 'collision').exists(), 'Rejected data was materialized'
            else:
                raise AssertionError('Identical model inputs crossed train/validation')

        check('reject resize-induced train/validation overlap before writing', resized_collision)
        with TestClient(api.app) as client:
            response = client.post('/api/projects', json={'name': 'Input regression checks'})
            response.raise_for_status()
            pid = response.json()['id']

            def folder_files(layout):
                return [('files', (path, png(np.full((64, 64, 3), color, np.uint8)), 'image/png'))
                        for path, color in layout]

            def split_folders():
                response = client.post(f'/api/projects/{pid}/classification-datasets', files=folder_files([
                    ('dataset/train/bolt/a.png', 10), ('dataset/train/nut/b.png', 20),
                    ('dataset/val/bolt/c.png', 30), ('dataset/val/nut/d.png', 40),
                    ('dataset/test/bolt/e.png', 50), ('dataset/test/nut/f.png', 60)]))
                assert response.status_code == 200, response.text
                body = response.json()
                assert body['classes'] == {'bolt': 2, 'nut': 2}, body
                assert body.get('excluded_test_images') == 2, body
                assert body['split_counts'] == {'bolt': {'train': 1, 'validation': 1},
                                                'nut': {'train': 1, 'validation': 1}}, body
                assert body['train_count'] == 2 and body['validation_count'] == 2, body
                manifest = api.project_dir(pid) / 'classification-datasets' / body['id'] / 'dataset.json'
                samples = external_training_samples(str(manifest), 'classifier', train_ratio=.95, seed=92)
                actual = {(int(cv2.imread(row['external_path'])[0, 0, 0]), row['split']) for row in samples}
                assert actual == {(10, 'train'), (20, 'train'), (30, 'validation'), (40, 'validation')}, actual

            def flat_folders():
                response = client.post(f'/api/projects/{pid}/classification-datasets', files=folder_files([
                    ('flat/bolt/a.png', 11), ('flat/bolt/b.png', 21),
                    ('flat/nut/c.png', 31), ('flat/nut/d.png', 41)]))
                assert response.status_code == 200, response.text
                body = response.json()
                assert body['classes'] == {'bolt': 2, 'nut': 2}, body
                manifest = api.project_dir(pid) / 'classification-datasets' / body['id'] / 'dataset.json'
                samples = external_training_samples(str(manifest), 'classifier')
                assert sorted(row['split'] for row in samples) == ['train', 'train', 'validation', 'validation']

            def reject_missing_validation():
                response = client.post(f'/api/projects/{pid}/classification-datasets', files=folder_files([
                    ('missing/train/bolt/a.png', 12), ('missing/train/nut/b.png', 22),
                    ('missing/test/bolt/c.png', 32), ('missing/test/nut/d.png', 42)]))
                assert response.status_code == 422, response.text

            def corrupt_video():
                response = client.post(f'/api/projects/{pid}/realtime/videos',
                                       files={'file': ('broken.mp4', b'not a video', 'video/mp4')})
                assert response.status_code == 422, response.text
                assert client.get(f'/api/projects/{pid}/realtime/videos').json() == []
                assert list((api.project_dir(pid) / 'realtime-videos').iterdir()) == []

            def valid_video():
                path = root / 'valid.avi'
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 5, (64, 64))
                assert writer.isOpened()
                writer.write(np.full((64, 64, 3), 90, np.uint8))
                writer.release()
                response = client.post(f'/api/projects/{pid}/realtime/videos',
                                       files={'file': ('valid.avi', path.read_bytes(), 'video/x-msvideo')})
                assert response.status_code == 200, response.text
                identifier = response.json()['id']
                assert client.delete(f'/api/projects/{pid}/realtime/videos/{identifier}').status_code == 200

            check('preserve split/class folders and exclude test images', split_folders)
            check('retain flat class folder splitting', flat_folders)
            check('reject train/test folders without validation', reject_missing_validation)
            check('reject corrupt video and clean upload and database', corrupt_video)
            check('accept decodable video', valid_video)

        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0 if all(row['passed'] for row in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
