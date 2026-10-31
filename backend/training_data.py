"""Materialize reviewed ROI snapshots for local supervised training.

Quality labels and model class labels are separate. This module never invents
class labels, negative images, validation samples, or filesystem names from them.
"""

import copy
import hashlib
import json
import math
from pathlib import Path

from .yolo_augmentation import YOLO_AUGMENTATION_KINDS, yolo_augmentation_options, hsv_probability

import cv2
import numpy as np

PREPROCESSING = 'full_roi_resize_linear_rgb_0_1_v1'


def resize_roi(image, size):
    """The same full-ROI, OpenCV bilinear resize used by inference."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('ROI 必須是有效的三通道影像')
    return image if image.shape[:2] == (size, size) else cv2.resize(
        image, (size, size), interpolation=cv2.INTER_LINEAR
    )


def _class_name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('每個訓練樣本／物件框都必須有明確類別')
    name = value.strip()
    if any(ord(char) < 32 for char in name) or len(name) > 200:
        raise ValueError('類別名稱不得包含控制字元，且長度不得超過 200 字元')
    return name


def _box(value):
    if not isinstance(value, dict):
        raise ValueError('物件框格式錯誤')
    try:
        x, y, w, h = (float(value[key]) for key in ('x', 'y', 'w', 'h'))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('物件框需要正規化 x、y、w、h') from exc
    # Rounded YOLO centers may cross either edge by a hair; those boxes are clamped.
    if (not all(math.isfinite(n) for n in (x, y, w, h))
            or min(x, y) < -0.000001 or min(w, h) <= 0
            or x + w > 1.000001 or y + h > 1.000001):
        raise ValueError('物件框必須位於 ROI 內，且寬高必須大於零')
    x, y = max(x, 0.), max(y, 0.)
    return {'label': _class_name(value.get('label')),
            'x': x, 'y': y, 'w': min(w, 1 - x), 'h': min(h, 1 - y)}


def prepare_dataset(method, samples, directory: Path, config, *, store=None):
    """Validate and copy prepared ROI images, with normalized ROI boxes.

    Input records: image_path (or path), split, target, optional id/group_id.
    Only explicit train/validation inputs are accepted. The caller owns original
    image alignment, ROI cropping, box clipping and project isolation.
    """
    if method not in ('classifier', 'detector'):
        raise ValueError('訓練方法必須是 classifier 或 detector')
    size = int(config.get('size', 256))
    if not 32 <= size <= 2048 or size % 32:
        raise ValueError('模型輸入尺寸必須介於 32 到 2048，且為 32 的倍數')
    if not samples:
        raise ValueError('請先選擇訓練與驗證樣本')
    records, classes = [], set()
    counts = {'train': 0, 'validation': 0, 'per_class': {}}
    seen, model_inputs, groups = {}, {}, {}
    for index, sample in enumerate(samples):
        split = sample.get('split')
        if split not in ('train', 'validation'):
            raise ValueError('訓練工作僅接受 train 與 validation；不得使用校準或測試集')
        path = Path(sample.get('image_path') or sample.get('path') or '')
        if not path.is_file():
            raise ValueError(f'找不到訓練影像：{sample.get("id", index)}')
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'無法解碼訓練影像：{sample.get("id", index)}')
        digest = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
        source_name = str(sample.get('name') or path.name)
        if digest in seen and seen[digest][0] != split:
            raise ValueError(f'相同影像內容不得跨越訓練集與驗證集（資料洩漏）：{seen[digest][1]}、{source_name}')
        if digest in seen:
            raise ValueError(f'訓練資料含有重複影像，請移除重複樣本：{seen[digest][1]}、{source_name}')
        seen[digest] = (split, source_name)
        resized = resize_roi(image, size)
        input_digest = hashlib.sha256(str(resized.shape).encode() + resized.tobytes()).hexdigest()
        if input_digest in model_inputs and model_inputs[input_digest][0] != split:
            raise ValueError(
                f'影像縮放為 {size}×{size} 後內容相同，不得跨越訓練集與驗證集（資料洩漏）：'
                f'{model_inputs[input_digest][1]}、{source_name}；請移除重複樣本或調整輸入尺寸'
            )
        model_inputs[input_digest] = (split, source_name)
        group = sample.get('group_id')
        if group:
            if group in groups and groups[group] != split:
                raise ValueError('相同群組不得跨越訓練集與驗證集（資料洩漏）')
            groups[group] = split
        target = sample.get('target') or {}
        if method == 'classifier':
            name = _class_name(target.get('classification_label'))
            boxes, names = [], {name}
        else:
            if 'boxes' not in target:
                raise ValueError('外部偵測資料必須提供 boxes；沒有物件時使用空陣列')
            raw_boxes = target['boxes']
            if not isinstance(raw_boxes, list):
                raise ValueError('外部偵測資料 boxes 必須是陣列')
            boxes = [_box(value) for value in raw_boxes]
            name, names = None, {box['label'] for box in boxes}
        counts[split] += 1
        for label in names:
            classes.add(label)
            counts['per_class'].setdefault(label, {'train': 0, 'validation': 0})[split] += 1
        records.append((path, split, name, boxes, digest))
    if method == 'classifier' and len(classes) < 2:
        raise ValueError('分類訓練至少需要兩個明確類別')
    if not classes:
        raise ValueError('偵測訓練至少需要一個物件類別')
    if not counts['train'] or not counts['validation']:
        raise ValueError('請分別提供 train 與 validation；不會自動挪用 test')
    for name, coverage in counts['per_class'].items():
        if not coverage['train'] or not coverage['validation']:
            raise ValueError(f'類別「{name}」需要同時出現在訓練集與驗證集')

    directory = Path(directory).resolve()
    if directory.exists() and any(directory.iterdir()):
        raise ValueError('訓練資料輸出目錄必須為空，避免混入舊樣本')
    directory.mkdir(parents=True, exist_ok=True)
    class_names = sorted(classes)
    mapping = {name: index for index, name in enumerate(class_names)}
    configured_operations = config.get('augmentations', [])
    native_options = yolo_augmentation_options(method, configured_operations)
    operations = [op for op in configured_operations if op.get('kind') not in YOLO_AUGMENTATION_KINDS]
    rng = np.random.default_rng(int(config.get('seed', 0)))
    source_counts = copy.deepcopy(counts)
    augmentation = {'operations': operations, 'added': 0, 'skipped_duplicates': 0, 'skipped_probability': 0,
                    'hsv_probability': hsv_probability(configured_operations),
                    'yolo_training': native_options if method == 'detector' else {}}
    output_digests = set()

    def image_digest(image):
        return hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()

    def write_sample(image, split, name, boxes, stem):
        split_path = 'train' if split == 'train' else 'val'
        if method == 'classifier':
            target = directory / split_path / f'class_{mapping[name]:06d}' / f'{stem}.png'
        else:
            target = directory / 'images' / split_path / f'{stem}.png'
            label_path = directory / 'labels' / split_path / f'{stem}.txt'
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text('\n'.join(
                f'{mapping[b["label"]]} {b["x"] + b["w"] / 2:.10f} '
                f'{b["y"] + b["h"] / 2:.10f} {b["w"]:.10f} {b["h"]:.10f}'
                for b in boxes
            ), encoding='utf-8')
        target.parent.mkdir(parents=True, exist_ok=True)
        if store is not None:
            store.materialize(store.put_image(image), target)
        else:
            success, encoded = cv2.imencode('.png', image)
            if not success:
                raise ValueError('訓練 ROI 影像無法保存')
            encoded.tofile(target)

    # Materialize all original samples first so a generated image cannot
    # duplicate any validation image, even one that appears later in the input.
    for index, (path, split, name, boxes, digest) in enumerate(records):
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image_digest(image) != digest:
            raise ValueError('準備過程中影像已變更，請重新建立資料快照')
        image = resize_roi(image, size)
        output_digests.add(image_digest(image))
        write_sample(image, split, name, boxes, f'sample_{index:08d}')
    if operations:
        from .augmentation import augment_image, sample_operations
        for index, (path, split, name, boxes, digest) in enumerate(records):
            if split != 'train':
                continue
            selected_operations = sample_operations(operations, rng)
            if not selected_operations:
                augmentation['skipped_probability'] += 1
                continue
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image_digest(image) != digest:
                raise ValueError('擴增過程中來源影像已變更')
            image, augmented_boxes = augment_image(resize_roi(image, size), boxes, selected_operations, rng)
            transformed_digest = image_digest(image)
            if transformed_digest in output_digests:
                augmentation['skipped_duplicates'] += 1
                continue
            output_digests.add(transformed_digest)
            write_sample(image, split, name, augmented_boxes, f'sample_{index:08d}_aug')
            augmentation['added'] += 1
            counts['train'] += 1
            for label in ({name} if method == 'classifier' else {b['label'] for b in boxes}):
                counts['per_class'][label]['train'] += 1

    data_path = directory
    if method == 'detector':
        data_path = directory / 'dataset.yaml'
        # JSON is valid YAML and quotes user labels without executable YAML tags.
        data_path.write_text(json.dumps({
            'path': directory.as_posix(), 'train': 'images/train', 'val': 'images/val',
            'names': class_names, 'nc': len(class_names), 'channels': 3,
        }, ensure_ascii=False, indent=2), encoding='utf-8')
    metadata = {
        'method': method, 'data_path': str(data_path), 'directory': str(directory),
        'class_names': class_names, 'class_mapping': mapping, 'counts': counts,
        'size': size, 'preprocessing': PREPROCESSING,
        'source_counts': source_counts, 'augmentation': augmentation,
    }
    (directory / 'dataset_manifest.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    return metadata
