"""Map optional workflow nodes to Ultralytics' native training augmentation."""
import math
import random

YOLO_AUGMENTATION_KINDS = frozenset({'augment_mosaic', 'augment_mixup', 'augment_cutmix', 'augment_hsv'})


def hsv_probability(operations):
    operation = next((op for op in operations if op.get('kind') == 'augment_hsv'), None)
    value = operation.get('augment_probability', .15) if operation else 0.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('HSV 擴增套用比例必須介於 0% 到 100%')
    return value


class RandomApply:
    def __init__(self, transform, probability):
        self.transform, self.probability = transform, probability

    def __call__(self, labels):
        if self.probability == 1 or (self.probability > 0 and random.random() < self.probability):
            return self.transform(labels)
        return labels


def configure_hsv_probability(dataset, operations):
    """Wrap only the train loader's HSV transform; keep boxes and val untouched."""
    probability = hsv_probability(operations)
    if probability == 1 or not any(op.get('kind') == 'augment_hsv' for op in operations):
        return
    from ultralytics.data.augment import RandomHSV
    transforms = dataset.transforms.transforms
    for index, transform in enumerate(transforms):
        if isinstance(transform, RandomHSV):
            transforms[index] = RandomApply(transform, probability)
            return
    raise ValueError('目前 Ultralytics 資料流程無法設定 HSV 套用比例')


def yolo_augmentation_options(method, operations, supported=None):
    hsv_probability(operations)
    options = {'mosaic': 0., 'mixup': 0., 'cutmix': 0., 'hsv_h': 0., 'hsv_s': 0., 'hsv_v': 0., 'close_mosaic': 0}
    seen = set()
    for operation in operations:
        kind = operation.get('kind')
        if kind not in YOLO_AUGMENTATION_KINDS:
            continue
        if method != 'detector':
            raise ValueError('Mosaic／MixUp／CutMix／HSV 節點僅適用於 YOLO 物件偵測訓練')
        if kind in seen:
            raise ValueError('相同 YOLO 擴增節點不可重複')
        seen.add(kind)
        if kind == 'augment_hsv':
            updates = {key: operation.get(key, default) for key, default in (('hsv_h', .015), ('hsv_s', .4), ('hsv_v', .2))}
        else:
            updates = {kind.removeprefix('augment_'): operation.get('augment_probability', .15)}
        for key, value in updates.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'YOLO 擴增 {key} 必須介於 0 到 1')
            options[key] = value
    if supported is not None:
        missing = [key for key, value in options.items() if value and key not in supported]
        if missing:
            raise ValueError(f'目前 Ultralytics 不支援 {", ".join(missing)}；請升級本機套件或移除對應擴增節點')
        options = {key:value for key,value in options.items() if key in supported}
    return options
