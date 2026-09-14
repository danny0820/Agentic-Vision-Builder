"""Explicit workflow image selections and external supervised training inputs."""
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from .contracts import Box


def selected_images(project, images, purpose):
    ids = getattr(project.image_sets, purpose, [])
    lookup = {image['id']:image for image in images}
    if any(iid not in lookup for iid in ids):
        raise ValueError('流程選取的圖片已移除，請重新選取流程圖片')
    return [lookup[iid] for iid in ids]


def external_training_samples(path, method, *, train_ratio=.8, seed=0):
    manifest = Path(path).expanduser().resolve()
    if not path or not manifest.is_file():
        raise ValueError('請在訓練節點指定外部訓練資料集 JSON 路徑')
    try:
        body = json.loads(manifest.read_text(encoding='utf-8-sig'))
    except (ValueError, OSError) as exc:
        raise ValueError('無法讀取外部訓練資料集 JSON') from exc
    rows = body.get('samples') if isinstance(body,dict) else None
    if not isinstance(rows,list) or not 1<=len(rows)<=10000:
        raise ValueError('外部資料集須包含 1 到 10000 筆 samples')
    if body.get('format') == 'classification_folders_v1':
        if method != 'classifier':
            raise ValueError('分類資料夾僅適用於影像分類訓練')
        if not math.isfinite(train_ratio) or not .05 <= train_ratio <= .95:
            raise ValueError('訓練集比例必須介於 5% 到 95%')
        groups = {}
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get('target'), dict):
                raise ValueError('分類資料夾 samples 每筆必須是含 target 的物件')
            if not isinstance(row.get('image_path'), str) or not row['image_path'].strip():
                raise ValueError('分類資料夾 samples 每筆必須提供 image_path')
            label = row['target'].get('classification_label')
            if not isinstance(label, str) or not label.strip():
                raise ValueError('分類資料夾缺少類別名稱')
            groups.setdefault(label, []).append(row)
        if len(groups) < 2:
            raise ValueError('分類訓練至少需要兩個類別')
        for label, group in groups.items():
            if len(group) < 2:
                raise ValueError(f'類別「{label}」至少需要 2 張圖片')
            # Stable across requests; the configured seed controls the shuffle.
            ordered = sorted(group, key=lambda row: hashlib.sha256(
                f'{seed}:{row["image_path"]}'.encode()).hexdigest())
            train_count = min(len(group) - 1, max(1, math.floor(len(group) * train_ratio + .5)))
            for index, row in enumerate(ordered):
                row['split'] = 'train' if index < train_count else 'validation'
    samples = []
    for index,row in enumerate(rows):
        if not isinstance(row,dict) or row.get('split') not in ('train','validation'):
            raise ValueError('外部訓練資料必須明確指定 train 或 validation')
        image_path = Path(str(row.get('image_path','')))
        if not image_path.is_absolute():
            image_path = manifest.parent/image_path
        image_path = image_path.resolve()
        if not image_path.is_file():
            raise ValueError(f'找不到外部訓練圖片：第 {index+1} 筆')
        content = image_path.read_bytes()
        image = cv2.imdecode(np.frombuffer(content,np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'無法解碼外部訓練圖片：第 {index+1} 筆')
        target = row.get('target',{})
        if not isinstance(target,dict):
            raise ValueError('外部資料集 target 必須是物件')
        if method=='classifier':
            label = target.get('classification_label')
            if not isinstance(label,str) or not label.strip():
                raise ValueError('分類資料集每張圖片需提供 target.classification_label')
            target = {'classification_label':label.strip()}
        else:
            if not isinstance(target.get('boxes'),list):
                raise ValueError('偵測資料集每張圖片需提供 target.boxes；沒有物件時請明確使用空陣列')
            target = {'boxes':[Box.model_validate(box).model_dump() for box in target['boxes']]}
        digest = hashlib.sha256(content).hexdigest()
        samples.append({'id':f'external-{index}-{digest[:12]}','sha':digest,'name':image_path.name,
            'width':image.shape[1],'height':image.shape[0], 'external_path':str(image_path),
            'split':row['split'],'target':target,'group_id':str(row.get('group_id',''))})
    return samples
