"""Optional, reproducible training variants with exact normalized box geometry."""
import copy
import math

import cv2
import numpy as np


def sample_operations(operations, rng):
    selected = []
    for operation in operations:
        probability = operation.get('augment_probability', .15)
        if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError('擴增套用比例必須介於 0% 到 100%')
        if probability == 1 or (probability > 0 and rng.random() < probability):
            selected.append(operation)
    return selected


def augment_image(image, boxes, operations, rng):
    image, boxes = image.copy(), copy.deepcopy(boxes)
    for operation in operations:
        kind = operation['kind']
        if kind == 'augment_flip':
            axis = operation.get('flip_axis', 'horizontal')
            horizontal, vertical = axis in ('horizontal', 'both'), axis in ('vertical', 'both')
            if not horizontal and not vertical:
                raise ValueError('無效的翻轉擴增方向')
            image = cv2.flip(image, -1 if horizontal and vertical else 1 if horizontal else 0)
            for box in boxes:
                if horizontal:
                    box['x'] = max(0., 1 - box['x'] - box['w'])
                if vertical:
                    box['y'] = max(0., 1 - box['y'] - box['h'])
        elif kind == 'augment_rotate':
            angle = operation.get('rotation_angle', 90)
            if angle not in (90, 180, 270):
                raise ValueError('旋轉擴增支援順時針 90、180 或 270 度')
            image = np.ascontiguousarray(np.rot90(image, -(angle // 90)))
            for box in boxes:
                x, y, w, h = (box[key] for key in ('x', 'y', 'w', 'h'))
                if angle == 90:
                    x, y, w, h = 1 - y - h, x, h, w
                elif angle == 180:
                    x, y = 1 - x - w, 1 - y - h
                else:
                    x, y, w, h = y, 1 - x - w, h, w
                box.update(x=max(0., x), y=max(0., y), w=w, h=h)
        elif kind == 'augment_color':
            brightness = operation.get('augment_brightness', 20)
            contrast = operation.get('augment_contrast', .2)
            if not 0 <= brightness <= 100 or not 0 <= contrast <= .9:
                raise ValueError('亮度／對比擴增強度超出範圍')
            alpha, beta = rng.uniform(1 - contrast, 1 + contrast), rng.uniform(-brightness, brightness)
            image = np.clip((image.astype(np.float32) - 127.5) * alpha + 127.5 + beta, 0, 255).astype(np.uint8)
        else:
            raise ValueError('不支援的資料擴增節點')
    return image, boxes
