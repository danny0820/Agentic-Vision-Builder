"""Real PatchCore API validation on a small, disjoint MVTec AD bottle subset.

Provide a locally downloaded original ``bottle`` directory. No inference or
training is mocked, and no running service or external Agent provider is used.
The dataset remains subject to MVTec's CC BY-NC-SA 4.0 license. This small
functional check is not the official MVTec benchmark or an industrial accuracy
claim. Truth is joined externally because workflow images are unlabeled.
"""

import argparse
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
SOURCE = 'https://www.mvtec.com/research-teaching/datasets/mvtec-ad'
LICENSE = 'https://creativecommons.org/licenses/by-nc-sa/4.0/'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf-8')


def good(response):
    if response.status_code != 200:
        raise RuntimeError(f'{response.request.url.path}: {response.status_code} '
                           f'{response.text[:2000]}')
    return response.json()


def wait_job(client, response, timeout=1800):
    job = good(response)
    deadline, previous = time.monotonic() + timeout, None
    while job['status'] in ('queued', 'running'):
        status = (job['status'], job.get('stage'), job.get('progress'))
        if status != previous:
            print(f'job {job["id"]}: {status}', flush=True)
            previous = status
        if time.monotonic() > deadline:
            good(client.post(f'/api/jobs/{job["id"]}/cancel'))
            raise RuntimeError('Job timed out; cancellation requested')
        time.sleep(.25)
        job = good(client.get(f'/api/jobs/{job["id"]}'))
    if job['status'] != 'completed' or any(row.get('error') for row in job.get('results', [])):
        raise RuntimeError(json.dumps(job, ensure_ascii=False))
    return job


def copy_subset(source, directory):
    selections = [('golden', 'train/good/000.png')]
    selections += [('train', f'train/good/{index:03d}.png') for index in range(1, 17)]
    selections += [('calibration', f'test/good/{index:03d}.png') for index in range(4)]
    selections += [('test', f'test/good/{index:03d}.png') for index in range(4, 12)]
    for defect in ('broken_large', 'broken_small', 'contamination'):
        selections += [('calibration', f'test/{defect}/{index:03d}.png') for index in range(2)]
        selections += [('test', f'test/{defect}/{index:03d}.png') for index in range(2, 6)]
    rows = []
    for split, relative in selections:
        original, target = source / relative, directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
        row = {'path': relative, 'sha256': sha(target), 'bytes': target.stat().st_size,
               'split': split, 'actual': 'OK' if '/good/' in relative else 'NG'}
        if row['actual'] == 'NG':
            kind, filename = Path(relative).parts[1:]
            mask = f'ground_truth/{kind}/{Path(filename).stem}_mask.png'
            mask_path = directory / mask
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / mask, mask_path)
            row.update(mask_path=mask, mask_sha256=sha(mask_path))
        rows.append(row)
    assert len({row['sha256'] for row in rows}) == len(rows), 'Duplicate images across splits'
    for name in ('license.txt', 'readme.txt'):
        shutil.copyfile(source / name, directory / name)
    manifest = {'dataset': 'MVTec AD bottle', 'source': SOURCE, 'license': LICENSE,
                'acquisition': 'Copied from an existing local original-format dataset cache; not redownloaded',
                'original_cache': str(source), 'seed': None,
                'selection': 'Lexicographic numeric image IDs; deterministic and disjoint',
                'counts': {split: sum(row['split'] == split for row in rows)
                           for split in ('golden', 'train', 'calibration', 'test')},
                'images': rows}
    save(directory / 'manifest.json', manifest)
    return manifest


def switch(client, pid, mode, **changes):
    project = good(client.get(f'/api/projects/{pid}'))
    project.update(copy.deepcopy(project['workspaces'].get(f'patchcore:{mode}', {})))
    project.update(method='patchcore', mode=mode, **changes)
    return good(client.put(f'/api/projects/{pid}', json=project))


def recipe(with_preparation, size):
    from backend.contracts import Edge, LABELS, Node, NodeData, template
    workflow = template('patchcore', with_preparation, 'train')
    if with_preparation:
        index = next(i for i, node in enumerate(workflow.nodes) if node.data.kind == 'preprocess')
        for kind, options in reversed([
                ('image_adjust', {'brightness': 3, 'contrast': 1.02}),
                ('denoise', {'blur_kernel': 3}), ('grayscale', {}),
                ('clahe', {'clip_limit': 1.5, 'tile_grid_size': 8})]):
            workflow.nodes.insert(index, Node(id=f'prep-{kind}', data=NodeData(
                kind=kind, label=LABELS[kind], **options)))
        workflow.edges = [Edge(id=f'edge-{index}', source=left.id, target=right.id)
                          for index, (left, right) in enumerate(zip(workflow.nodes, workflow.nodes[1:]))]
    for node in workflow.nodes:
        if node.data.kind == 'preprocess':
            node.data.size = size
        if node.data.kind == 'align':
            node.data.match_threshold = .55
    return workflow.model_dump()


def choose_threshold(rows, truths):
    scores = sorted({row['image_score'] for row in rows})
    candidates = [0., scores[-1] + 1.] + [(a + b) / 2 for a, b in zip(scores, scores[1:])]
    def quality(threshold):
        normal = [row for row in rows if truths[row['image_id']] == 'OK']
        defective = [row for row in rows if truths[row['image_id']] == 'NG']
        specificity = sum(row['image_score'] <= threshold for row in normal) / len(normal)
        recall = sum(row['image_score'] > threshold for row in defective) / len(defective)
        return (specificity + recall) / 2
    best = max(candidates, key=lambda threshold: (quality(threshold), threshold))
    return best, quality(best)


def validate_traces(rows, with_preparation, size):
    """Check actual executed node shapes and alignment-to-original coordinates."""
    for row in rows:
        traces = {trace['kind']: trace for trace in row['traces']}
        height, width = traces['input']['shape']
        if with_preparation:
            offset = [int(.05 * width), int(.05 * height)]
            expected_shape = [round(.95 * height) - offset[1],
                              round(.95 * width) - offset[0]]
            translation = traces['align']['payload']['translation']
            assert traces['align']['payload']['match_score'] >= .55
            offset = [value + shift for value, shift in zip(offset, translation)]
            for kind in ('image_adjust', 'denoise', 'grayscale', 'clahe'):
                assert traces[kind]['shape'] == expected_shape
        else:
            offset, expected_shape = [0, 0], [height, width]
        assert traces['preprocess']['shape'] == [size, size]
        assert traces['crop']['shape'] == expected_shape
        assert traces['patchcore']['shape'] == expected_shape
        assert row['offset'] == offset
        assert row['roi_bounds'] == [*offset, offset[0] + expected_shape[1],
                                     offset[1] + expected_shape[0]]


def experiment(client, args, manifest, name, with_preparation):
    from backend.evaluation import summarize
    started = time.monotonic()
    project = good(client.post('/api/projects', json={'name': f'MVTec bottle {name}'}))
    pid = project['id']
    splits = {split: [] for split in ('train', 'calibration', 'test')}
    truths, sources, golden_id = {}, {}, None
    for item in manifest['images']:
        path = args.run_dir / 'dataset' / item['path']
        iid = good(client.post(f'/api/projects/{pid}/images', files={
            'file': (item['path'].replace('/', '-'), path.read_bytes(), 'image/png')}))['id']
        truths[iid], sources[iid] = item['actual'], item['path']
        if item['split'] == 'golden':
            golden_id = iid
        else:
            splits[item['split']].append(iid)
    flow = recipe(with_preparation, args.size)
    config = {'model_path': str(args.model_path), 'size': args.size,
              'coreset_ratio': .1, 'max_vectors': 1024, 'device': args.device, 'seed': 37}
    settings = {'workflow': flow, 'image_sets': splits, 'training': config,
                'roi': {'x': .05, 'y': .05, 'w': .9, 'h': .9} if with_preparation
                       else {'x': 0, 'y': 0, 'w': 1, 'h': 1},
                'golden_id': golden_id if with_preparation else None,
                'template_roi': {'x': .15, 'y': .15, 'w': .7, 'h': .7} if with_preparation else None}
    switch(client, pid, 'train', **settings)
    preview = wait_job(client, client.post(f'/api/projects/{pid}/run', json={
        'target_id': next(node['id'] for node in flow['nodes'] if node['data']['kind'] == 'preprocess'),
        'image_id': splits['train'][0]}))
    trained = wait_job(client, client.post(f'/api/projects/{pid}/train', json={'method': 'patchcore'}))
    artifact = next(row for row in good(client.get(f'/api/projects/{pid}/artifacts'))
                    if row['id'] == trained['artifact_id'])
    calibration = wait_job(client, client.post(f'/api/projects/{pid}/calibration-runs',
                                               json={'artifact_id': artifact['id']}))
    threshold, calibration_accuracy = choose_threshold(calibration['results'], truths)
    rules = {'threshold': threshold, 'pixel_threshold': threshold, 'min_area': 20}
    good(client.post(f'/api/jobs/{calibration["id"]}/calibrate', json=rules))
    version = good(client.post(f'/api/projects/{pid}/versions', json={
        'artifact_id': artifact['id'], 'name': f'{name} calibrated',
        'calibration_job_id': calibration['id']}))
    switch(client, pid, 'inference', image_sets=splits)
    good(client.post(f'/api/projects/{pid}/versions/{version["id"]}/activate'))
    inference = wait_job(client, client.post(f'/api/projects/{pid}/run', json={'split': 'test'}))
    assert inference['version_id'] == version['id']
    api_evaluation = good(client.post(f'/api/jobs/{inference["id"]}/evaluate', json=version['rules']))
    assert api_evaluation['counts']['failed'] == 0
    assert api_evaluation['counts']['unlabeled'] == len(splits['test'])
    evaluated = [{**row, 'actual': truths[row['image_id']], 'source_path': sources[row['image_id']]}
                 for row in inference['results']]
    validate_traces(inference['results'], with_preparation, args.size)
    for row in inference['results']:
        for view in ('crop', 'overlay', 'heat'):
            response = client.get(row[view])
            assert response.status_code == 200 and response.headers['content-type'] == 'image/png'
    # Inference always uses the published version even after an edited train draft.
    switch(client, pid, 'train', roi={'x': .2, 'y': .2, 'w': .6, 'h': .6}, threshold=9999.)
    switch(client, pid, 'inference')
    repeated = wait_job(client, client.post(f'/api/projects/{pid}/run', json={
        'image_id': splits['test'][0]}))
    assert repeated['snapshot']['roi'] == version['recipe']['roi']
    assert repeated['results'][0]['image_score'] == inference['results'][0]['image_score']
    leakage = client.post(f'/api/projects/{pid}/run', json={'image_id': splits['train'][0]})
    assert leakage.status_code == 422, 'Training data must not enter independent inference'
    exported = client.get(f'/api/projects/{pid}/export')
    assert exported.status_code == 200
    with zipfile.ZipFile(io.BytesIO(exported.content)) as archive:
        assert len([name for name in archive.namelist() if name.startswith('images/')]) == len(manifest['images'])
    (args.run_dir / f'{name}-export.zip').write_bytes(exported.content)
    result = {'name': name, 'project_id': pid, 'preview_job_id': preview['id'],
              'training_job_id': trained['id'], 'artifact_id': artifact['id'],
              'metadata': artifact['metadata'], 'config': config, 'workflow': flow,
              'calibration_job_id': calibration['id'], 'version_id': version['id'],
              'inference_job_id': inference['id'], 'rules': rules,
              'calibration_balanced_accuracy': calibration_accuracy,
              'threshold_selection': 'Maximize balanced accuracy using calibration split only; ties choose higher threshold',
              'evaluation': summarize(evaluated, 'patchcore'), 'results': evaluated,
              'api_evaluation_counts': api_evaluation['counts'],
              'checks': {'upload': True, 'training_preview': True, 'train': True,
                         'calibrate': True, 'publish_activate': True, 'heldout_inference': True,
                         'all_result_images_readable': True, 'version_recipe_immutable': True,
                         'executed_node_shapes_and_original_roi_coordinates': True,
                         'training_test_leakage_rejected': True, 'project_export': True},
              'elapsed_seconds': round(time.monotonic() - started, 2)}
    save(args.run_dir / f'{name}-report.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path, help='Original MVTec AD bottle directory')
    parser.add_argument('--run-dir', type=Path, default=REPO / 'data/system-validation-20260922/anomaly')
    parser.add_argument('--model-path', type=Path, default=REPO / 'models/wide_resnet50_2-95faca4d.pth')
    parser.add_argument('--size', type=int, default=128)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    args.run_dir, args.dataset, args.model_path = (path.resolve() for path in
        (args.run_dir, args.dataset, args.model_path))
    if (args.run_dir / 'runtime').exists():
        parser.error('Use a fresh --run-dir; existing isolated runtime will not be overwritten')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    os.environ['INSPECTFLOW_DATA'] = str(args.run_dir / 'runtime')
    os.environ['PATCHCORE_MODEL_PATH'] = str(args.model_path)
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
    import torch
    torch.set_num_threads(4)
    from fastapi.testclient import TestClient
    from backend.main import app
    manifest = copy_subset(args.dataset, args.run_dir / 'dataset')
    report = {'dataset_manifest': 'dataset/manifest.json', 'source': SOURCE, 'license': LICENSE,
              'model_sha256': sha(args.model_path), 'torch': torch.__version__,
              'all_exposed_patchcore_backbones': ['wide_resnet50_2'], 'experiments': [],
              'limits': ['Small deterministic subset; not the full MVTec benchmark or an industrial accuracy claim.',
                         'Image-level truth is joined from the public dataset externally; workflow API images are unlabeled.',
                         'Pixel masks are retained but image-level metrics do not measure localization accuracy.',
                         'No physical camera or external Agent provider is exercised.']}
    with TestClient(app) as client:
        for name, prepared in [('baseline', False), ('alignment-roi-preprocessing', True)]:
            print(f'Start {name}', flush=True)
            report['experiments'].append(experiment(client, args, manifest, name, prepared))
            save(args.run_dir / 'report.json', report)
    print(json.dumps({'report': str(args.run_dir / 'report.json'),
                      'experiments': [{key: experiment[key] for key in ('name', 'evaluation', 'checks', 'elapsed_seconds')}
                                      for experiment in report['experiments']]}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
