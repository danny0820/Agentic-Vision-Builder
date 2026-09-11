"""Verify installed local model adapters with disposable data.

Run from the repository root: python -m scripts.smoke_models
No models are downloaded. By default a tiny synthetic image is used; pass
--image path/to/photo.jpg to inspect a real local image. This checks execution,
not industrial accuracy. API/version workflow regression lives in pytest.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np


def load_environment(root):
    path = root / '.env'
    if path.exists():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if line.strip() and not line.lstrip().startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                os.environ.setdefault(key.strip(), value.strip().strip('\"\''))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, help='Optional local BGR-decodable inspection image')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    load_environment(root)
    if args.image:
        image = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            parser.error('Cannot decode --image')
    else:
        image = np.full((80, 120, 3), (90, 100, 110), np.uint8)
        cv2.rectangle(image, (35, 20), (75, 60), (170, 180, 190), -1)
    from backend import patchcore, supervised
    try:
        import torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
    except ImportError:
        pass
    results = {}
    with tempfile.TemporaryDirectory(prefix='inspectflow-real-models-') as temporary:
        for kind in ('patchcore', 'classifier', 'detector'):
            started = time.perf_counter()
            try:
                if kind == 'patchcore':
                    config = {'size': 256, 'coreset_ratio': 0.1, 'seed': 0, 'device': 'cpu'}
                    second = cv2.convertScaleAbs(image, alpha=1, beta=3)
                    directory = Path(temporary) / 'bank'
                    metadata = patchcore.fit([image, second], directory, config)
                    anomaly_map, score = patchcore.predict(image, directory, config)
                    assert anomaly_map.shape == image.shape[:2] and np.isfinite(anomaly_map).all()
                    results[kind] = {'status': 'passed', 'image_score': score,
                                     'vector_count': metadata['vector_count'],
                                     'model_signature': metadata['model_signature'],
                                     'score_method': metadata['score_method']}
                else:
                    key = 'CLASSIFIER_MODEL_PATH' if kind == 'classifier' else 'DETECTOR_MODEL_PATH'
                    location = os.getenv(key)
                    if not location or not Path(location).is_file():
                        raise RuntimeError(f'Missing trusted local {key}')
                    result = supervised.predict(kind, image, 224 if kind == 'classifier' else 640,
                                                model_path=location, device='cpu')
                    if kind == 'classifier':
                        assert result.get('classes'), 'Classification returned no class probabilities'
                        best = max(result['classes'], key=lambda item: item['confidence'])
                        details = {'predicted_class': best['name'], 'confidence': best['confidence']}
                    else:
                        assert isinstance(result.get('detections'), list)
                        details = {'detections': len(result['detections'])}
                    results[kind] = {'status': 'passed', **details, 'decision': 'UNSCORED'}
                results[kind]['ms'] = round((time.perf_counter() - started) * 1000, 1)
            except Exception as exc:
                results[kind] = {'status': 'incomplete', 'reason': str(exc)}
    print(json.dumps({'models': results, 'input': 'local image' if args.image else 'synthetic image',
                      'accuracy_claim': False}, indent=2, ensure_ascii=False))
    return 1 if any(result['status'] != 'passed' for result in results.values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
