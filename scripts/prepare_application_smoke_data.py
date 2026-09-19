"""Download a tiny pinned Fruits-360 subset and compose reproducible demo inputs.

This prepares workflow smoke data, not an industrial accuracy benchmark. Real
photos are preserved verbatim; the montage/video are explicitly derived media.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import time
from urllib.parse import quote, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

import cv2
import numpy as np

REPOSITORY = 'fruits-360/fruits-360-100x100'
REVISION = '911836bb2351860687a0f6a45f0e7f39295fa4d0'
LICENSE_URL = 'https://creativecommons.org/licenses/by-sa/4.0/'
SOURCE_PAGE = f'https://github.com/{REPOSITORY}/tree/{REVISION}'
CLASSES = {'apple': 'Apple Braeburn 1', 'banana': 'Banana 1', 'orange': 'Orange 1'}
ALLOWED_HOSTS = {'api.github.com', 'raw.githubusercontent.com', 'github.com'}
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / 'data' / 'application-smoke-fixtures'


def validate_relative_path(value):
    path = PurePosixPath(value)
    if (not isinstance(value, str) or not value or '\\' in value or ':' in value
            or path.is_absolute() or any(part in {'..', '.'} for part in value.split('/'))):
        raise ValueError('Unsafe relative fixture path')
    return path


def safe_destination(root, relative):
    path = root / validate_relative_path(relative)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Fixture destination escapes the output directory')
    return path


def check_url(url):
    parsed = urlparse(url)
    if parsed.scheme != 'https' or parsed.hostname not in ALLOWED_HOSTS or parsed.username or parsed.password:
        raise ValueError('Only the expected public GitHub HTTPS sources are allowed')


class PublicRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def bounded_download(url, destination, *, max_bytes=1024 * 1024, opener=None):
    """Bound bytes and redirects; replace the destination only after success."""
    check_url(url)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.part')
    request = Request(url, headers={'User-Agent': 'InspectFlow-public-data-smoke/1.0'})
    open_request = opener or build_opener(PublicRedirects()).open
    try:
        with open_request(request, timeout=30) as response:
            check_url(response.geturl())
            declared = response.headers.get('Content-Length')
            if declared and int(declared) > max_bytes:
                raise ValueError('Download exceeds configured byte limit')
            total = 0
            with temporary.open('wb') as target:
                while chunk := response.read(65536):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError('Download exceeds configured byte limit')
                    target.write(chunk)
        temporary.replace(destination)
        return destination
    finally:
        temporary.unlink(missing_ok=True)


def blob_sha(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


def select_spread(files, count):
    if not isinstance(count, int) or count < 1 or len(files) < count:
        raise ValueError('There are not enough source images for this subset')
    ordered = sorted(files, key=lambda item: (int(re.search(r'(\d+)_100\.jpg$', item['name'])[1]), item['name']))
    indices = [round(index * (len(ordered)-1) / (count-1)) for index in range(count)] if count > 1 else [0]
    return [ordered[index] for index in indices]


def metadata(root, relative):
    cache_path = safe_destination(root, f'metadata/{relative.replace("/", "_")}.json')
    if not cache_path.exists():
        url = f'https://api.github.com/repos/{REPOSITORY}/contents/{quote(relative)}?ref={REVISION}'
        bounded_download(url, cache_path, max_bytes=2 * 1024 * 1024)
    value = json.loads(cache_path.read_text(encoding='utf-8'))
    if not isinstance(value, list):
        raise ValueError('Unexpected public dataset directory response')
    return [item for item in value if item.get('type') == 'file' and re.fullmatch(r'(?:r\d*_)?\d+_100\.jpg', item.get('name', ''))]


def image_record(root, task):
    split, source_split, label, item = task
    relative = f'fruits/{split}/{label}/{item["name"]}'
    path = safe_destination(root, relative)
    source_path = f'{source_split}/{CLASSES[label]}/{item["name"]}'
    source_url = f'https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{quote(source_path)}'
    if not path.exists() or blob_sha(path.read_bytes()) != item['sha']:
        bounded_download(source_url, path, max_bytes=256 * 1024)
    raw = path.read_bytes()
    if blob_sha(raw) != item['sha']:
        raise ValueError(f'Public source Git blob hash mismatch: {source_path}')
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (100, 100, 3):
        raise ValueError(f'Expected a valid 100x100 fruit photo: {source_path}')
    rotation = item['name'].split('_')[0] if item['name'].startswith('r') else 'base'
    return {'id': f'{split}:{label}:{item["name"]}', 'path': relative,
            'source_url': source_url, 'source_split': source_split, 'split': split,
            'source_class': CLASSES[label], 'class_name': label, 'rotation_prefix': rotation,
            'group_id': f'fruits360:{REVISION}:{source_split}:{CLASSES[label]}:{rotation}',
            'source_git_blob_sha1': item['sha'], 'sha256': hashlib.sha256(raw).hexdigest(),
            'decoded_sha256': hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest(),
            'size_bytes': len(raw), 'width': 100, 'height': 100, 'license': 'CC-BY-SA-4.0'}


def compose_fruit_sequence(root, sources):
    """Translate held-out real photos across a line; record composition truth."""
    if len(sources) != 3 or {item['class_name'] for item in sources} != {'apple', 'banana', 'orange'}:
        raise ValueError('Composition needs one apple, banana, and orange source')
    output = root / 'composed'
    output.mkdir(parents=True, exist_ok=True)
    pictures = [cv2.imread(str(safe_destination(root, item['path']))) for item in sources]
    if any(image is None for image in pictures):
        raise ValueError('A composition source image is missing')
    # 640x640 matches the detector's square inference preprocessing. Each fruit
    # travels in a separate lane, keeping identity/crossing expectations clear.
    pictures = [cv2.resize(image, (160, 160), interpolation=cv2.INTER_CUBIC) for image in pictures]
    frame_count = 36
    fps = 12.
    video_path = output / 'fruit-crossing-composed.avi'
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'MJPG'), fps, (640, 640))
    if not writer.isOpened():
        raise ValueError('OpenCV MJPG video writer unavailable')
    objects = []
    try:
        for frame_index in range(frame_count):
            canvas = np.full((640, 640, 3), 255, dtype=np.uint8)
            row = []
            for index, (source, picture) in enumerate(zip(sources, pictures)):
                x = round(25 + frame_index * 420 / (frame_count-1))
                y = 35 + index * 195
                canvas[y:y+160, x:x+160] = picture
                row.append({'object_id': source['id'], 'class_name': source['class_name'],
                            'bbox': [x, y, x+160, y+160], 'source_id': source['id']})
            cv2.putText(canvas, 'COMPOSED TEST SEQUENCE - Fruits-360 photos', (12, 623),
                        cv2.FONT_HERSHEY_SIMPLEX, .43, (70, 70, 70), 1, cv2.LINE_AA)
            writer.write(canvas)
            if frame_index == frame_count // 2:
                cv2.imwrite(str(output / 'three-fruits-composed.png'), canvas)
            objects.append(row)
    finally:
        writer.release()
    result = {'kind': 'composed_sequence_from_real_photos', 'source_ids': [item['id'] for item in sources],
              'video_path': str(video_path.relative_to(root)), 'image_path': 'composed/three-fruits-composed.png',
              'frame_count': frame_count, 'fps': fps, 'width': 640, 'height': 640,
              'line': {'x1': .5, 'y1': 0., 'x2': .5, 'y2': 1.},
              'expected_crossings': {'apple': 1, 'banana': 1, 'orange': 1, 'total': 3},
              'objects': objects, 'license': 'CC-BY-SA-4.0',
              'modifications': 'Resized isolated photos, placed on a white canvas, translated horizontally, added provenance caption, encoded as MJPG.',
              'limitations': 'Composed input exercises application plumbing; it is not production footage or an accuracy benchmark.'}
    for key in ('video_path', 'image_path'):
        raw = (root / result[key]).read_bytes()
        result[key.removesuffix('_path') + '_sha256'] = hashlib.sha256(raw).hexdigest()
    (output / 'ground-truth.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def prepare_detector_crops(root, manifest, model_path, device='cpu'):
    """Use real detector boxes on photo compositions matching live crop geometry.

    Each frame uses three photos from the same split. A crop must come from an
    actual matching-class detection whose center is inside that source's lane;
    missing/ambiguous predictions never fall back to a ground-truth rectangle.
    """
    import torch
    from backend import supervised
    root = Path(root).resolve()
    model_path = Path(model_path).resolve()
    if not model_path.is_file():
        raise ValueError('Provide an existing trusted detector checkpoint')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = supervised.load_model('detector', str(model_path), device)
    available = {split: {label: 0 for label in CLASSES} for split in ('train', 'validation', 'test')}
    frames = []
    for item in manifest['images']:
        for key in list(item):
            if key.startswith('classifier_'):
                del item[key]
    for split in available:
        by_class = {label: [item for item in manifest['images'] if item['split'] == split and item['class_name'] == label] for label in CLASSES}
        if not all(by_class.values()):
            continue
        counts = {len(items) for items in by_class.values()}
        if len(counts) != 1:
            raise ValueError('Detector crop preparation expects balanced source classes')
        for index in range(next(iter(counts))):
            source_items = [items[index] for items in by_class.values()]
            canvas = np.full((640, 640, 3), 255, dtype=np.uint8)
            for lane, source in enumerate(source_items):
                photo = cv2.imread(str(safe_destination(root, source['path'])))
                if photo is None:
                    raise ValueError(f'Cannot read source photo: {source["path"]}')
                canvas[35+lane*195:195+lane*195, 240:400] = cv2.resize(photo, (160, 160), interpolation=cv2.INTER_CUBIC)
            relative_frame = f'composed/detector-crop-inputs/{split}/{index:03d}.png'
            frame_path = safe_destination(root, relative_frame)
            frame_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(frame_path), canvas):
                raise ValueError('Cannot write detector crop source composition')
            prediction = supervised.predict('detector', canvas, 640, str(model_path), device, loaded_model=model)
            frames.append({'path': relative_frame, 'source_ids': [source['id'] for source in source_items],
                           'detections': prediction['detections']})
            for lane, source in enumerate(source_items):
                candidates = []
                for detection in prediction['detections']:
                    if detection['name'] != source['class_name'] or detection['confidence'] < .4:
                        continue
                    left, top, right, bottom = detection['bbox']
                    center_x, center_y = (left+right)/2, (top+bottom)/2
                    if 240 <= center_x <= 400 and 35+lane*195 <= center_y <= 195+lane*195:
                        candidates.append(detection)
                if not candidates:
                    source['classifier_unavailable'] = 'no_target_detection_at_confidence_0.4'
                    continue
                if len(candidates) > 1:
                    source['classifier_unavailable'] = 'multiple_matching_target_detections'
                    continue
                detection = candidates[0]
                left, top, right, bottom = detection['bbox']
                bounds = [max(0, math.floor(left)), max(0, math.floor(top)), min(640, math.ceil(right)), min(640, math.ceil(bottom))]
                left, top, right, bottom = bounds
                if right <= left or bottom <= top:
                    source['classifier_unavailable'] = 'empty_detector_crop'
                    continue
                crop = canvas[top:bottom, left:right]
                relative = f'classifier-crops/{split}/{source["class_name"]}/{Path(source["path"]).stem}.png'
                target = safe_destination(root, relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(target), crop):
                    raise ValueError('Cannot write detector-derived classifier crop')
                source.update(classifier_path=relative,
                              classifier_detection={'bbox': bounds, 'raw_bbox': detection['bbox'], 'confidence': detection['confidence'],
                                                    'class_name': detection['name'], 'input_frame': relative_frame,
                                                    'input_source_ids': [item['id'] for item in source_items]},
                              classifier_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                              classifier_decoded_sha256=hashlib.sha256(str(crop.shape).encode()+crop.tobytes()).hexdigest())
                available[split][source['class_name']] += 1
    crop_hashes = {}
    for item in manifest['images']:
        digest = item.get('classifier_decoded_sha256')
        if digest is None:
            continue
        if digest in crop_hashes:
            raise ValueError(f'Duplicate decoded classifier crops: {crop_hashes[digest]}, {item["id"]}')
        crop_hashes[digest] = item['id']
    result = {'model_path': str(model_path), 'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
              'size': 640, 'confidence': .4, 'device': device, 'available': available,
              'method': 'Three real source photos from one split resized to160px in separate lanes of a640px white scene; actual matching-class model detections provide crop boxes.',
              'unavailable': [{'source_id': item['id'], 'reason': item['classifier_unavailable']} for item in manifest['images'] if item.get('classifier_unavailable')],
              'frames': frames, 'license': 'CC-BY-SA-4.0',
              'limitations': 'Ground-truth class selects a detector candidate during fixture preparation only. Inference still uses actual detector/classifier predictions. These composed crops are workflow smoke data.'}
    manifest['classifier_preparation'] = result
    samples = [{'image_path': str(root/item['classifier_path']), 'split': item['split'], 'group_id': item['group_id'],
                'target': {'classification_label': item['class_name']}} for item in manifest['images'] if item.get('classifier_path')]
    (root/'classification-crops-dataset.json').write_text(json.dumps({'name': 'Fruits360 real detector crop smoke subset', 'samples': samples}, ensure_ascii=False, indent=2), encoding='utf-8')
    (root/'classifier-crops-manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    (root/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def prepare(output=DEFAULT_OUTPUT):
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    tasks = []
    for label, source_class in CLASSES.items():
        train = metadata(root, f'Training/{source_class}')
        test = metadata(root, f'Test/{source_class}')
        tasks.extend(('train', 'Training', label, item) for item in select_spread(train, 16))
        # Keep the official split, with separate rotation prefixes for validation
        # versus held-out demo sources. Physical instance IDs are not supplied by
        # the source dataset, so do not claim physical-product independence.
        tasks.extend(('validation', 'Test', label, item) for item in select_spread(
            [item for item in test if not item['name'].startswith('r')], 6))
        tasks.extend(('test', 'Test', label, item) for item in select_spread(
            [item for item in test if item['name'].startswith('r_')], 6))
    with ThreadPoolExecutor(max_workers=4) as pool:
        images = list(pool.map(lambda task: image_record(root, task), tasks))
    hashes = {}
    for image in images:
        for field in ('sha256', 'decoded_sha256'):
            key = (field, image[field])
            if key in hashes:
                raise ValueError(f'Duplicate image content in subset: {image["path"]}, {hashes[key]}')
            hashes[key] = image['path']
    license_path = root / 'LICENSE-Fruits-360.txt'
    if not license_path.exists():
        bounded_download(f'https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/LICENSE', license_path, max_bytes=65536)
    credits = f'''Fruits-360 photographs: Mihai Oltean, Fruits-360 dataset, 2017-.
Source: {SOURCE_PAGE}
License: CC BY-SA 4.0 ({LICENSE_URL})
Downloaded source images remain unmodified. Generated montage/video resize and
translate these photos on a white canvas; optional classifier images are cut
from these compositions using actual detector predictions. All derived media
are distributed under CC BY-SA 4.0.
This tiny subset is only an application workflow smoke fixture. The official
Training/Test partitions and rotation-prefix provenance are retained; physical
fruit identity independence across those partitions is not guaranteed.
'''
    (root / 'ATTRIBUTION.txt').write_text(credits, encoding='utf-8')
    composed_sources = [next(item for item in images if item['class_name'] == label and item['split'] == 'test') for label in CLASSES]
    composed = compose_fruit_sequence(root, composed_sources)
    dataset = {'name': 'Fruits-360 tiny public application smoke subset', 'samples': [
        {'image_path': str(root / image['path']), 'split': image['split'], 'group_id': image['group_id'],
         'target': {'classification_label': image['class_name']}} for image in images]}
    (root / 'classification-dataset.json').write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest = {'schema_version': 1, 'dataset': 'Fruits-360 100x100', 'repository': REPOSITORY,
                'revision': REVISION, 'source_page': SOURCE_PAGE, 'license': 'CC-BY-SA-4.0', 'license_url': LICENSE_URL,
                'created_at': time.time(), 'images': images, 'composition': composed,
                'downloaded_image_bytes': sum(image['size_bytes'] for image in images),
                'split_policy': 'Official Training -> train; official Test base rotation -> validation; official Test r_ rotation -> test. No duplicate source bytes or decoded pixels.',
                'limitations': 'Small correlated rotation data. Physical-object independence is unverified. Composed motion is not real production video; report workflow correctness separately from recognition accuracy.'}
    (root / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--detector-model', type=Path, help='Optional trusted local detector; create actual detector-derived classifier crops')
    parser.add_argument('--device', default='cpu', choices=('cpu', 'cuda:0'))
    args = parser.parse_args()
    manifest = prepare(args.output)
    if args.detector_model:
        prepare_detector_crops(args.output, manifest, args.detector_model, args.device)
    print(json.dumps({'manifest': str(args.output.resolve() / 'manifest.json'),
                      'images': len(manifest['images']), 'downloaded_image_bytes': manifest['downloaded_image_bytes'],
                      'classes': list(CLASSES), 'composition': manifest['composition']['video_path']}, ensure_ascii=False))


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
