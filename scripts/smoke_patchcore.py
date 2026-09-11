"""Real local PatchCore smoke check on synthetic images; not an accuracy evaluation."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend import patchcore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--size', type=int, default=64)
    args = parser.parse_args()
    config = {'model_path': args.model_path, 'size': args.size,
              'coreset_ratio': 0.1, 'device': 'cpu', 'seed': 0}
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    first = np.full((80, 120, 3), 90, np.uint8)
    second = first.copy()
    second[:, :, 1] += 8
    query = first.copy()
    query[25:45, 45:65] = (230, 230, 230)
    with tempfile.TemporaryDirectory(prefix='inspectflow-patchcore-smoke-') as temporary:
        directory = Path(temporary)
        metadata = patchcore.fit([first, second], directory, config)
        normal_map, normal_score = patchcore.predict(first, directory, config)
        query_map, query_score = patchcore.predict(query, directory, config)
        assert normal_map.shape == first.shape[:2] and query_map.shape == query.shape[:2]
        assert np.isfinite(query_map).all() and np.isfinite(query_score)
        print(json.dumps({'torch': torch.__version__, 'device': 'cpu',
                          'model_signature': metadata['model_signature'],
                          'image_count': metadata['image_count'], 'vector_count': metadata['vector_count'],
                          'size': args.size, 'normal_score': normal_score, 'query_score': query_score,
                          'score_method': metadata['score_method'], 'roundtrip': 'passed',
                          'accuracy_claim': False}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
