"""Import paired browser image/YOLO label folders into a project manifest."""
import hashlib
import json
import math
from pathlib import PurePosixPath

from fastapi import HTTPException
from starlette.datastructures import UploadFile

from .classification_datasets import IMAGE_EXTENSIONS, MAX_BYTES, MAX_FILES, persist_image
from .training_data import _box, _class_name


def folder_files(form, field, extensions):
    from .training_datasets import relative_path
    files = form.getlist(field)
    if not 1 <= len(files) <= MAX_FILES:
        raise ValueError(f'請選擇{ "圖片" if field == "images" else "標註" }資料夾（最多 10000 個檔案）')
    result = {}
    for file in files:
        if not isinstance(file, UploadFile):
            raise ValueError('資料夾上傳格式錯誤')
        parts = relative_path(file.filename or '').split('/')
        if len(parts) < 2:
            raise ValueError('請選取完整資料夾')
        path = PurePosixPath('/'.join(parts[1:]))
        if path.suffix.lower() not in extensions:
            raise ValueError('資料夾含不支援的檔案格式')
        key = str(path.with_suffix(''))
        if key in result:
            raise ValueError(f'重複檔名無法配對：{key}')
        result[key] = file
    return result


def split_rows(rows, ratio, seed):
    """Honor explicit splits; otherwise reserve class coverage on both sides."""
    if any(row['split'] for row in rows):
        if not all(row['split'] for row in rows):
            raise ValueError('請勿混用已分組與未分組圖片；請統一使用 train／val 子資料夾')
        return
    ordered = sorted(range(len(rows)), key=lambda i: hashlib.sha256(f'{seed}:{rows[i]["source"]}'.encode()).hexdigest())
    labels = [{box['label'] for box in row['target']['boxes']} for row in rows]
    remaining = {name: sum(name in group for group in labels) for name in set().union(*labels)}
    if any(count < 2 for count in remaining.values()):
        raise ValueError('每個類別至少需要 2 張圖片，才能分配至訓練集與驗證集')
    validation = set()
    covered = set()
    def safe(index):
        return index not in validation and all(remaining[name] > 1 for name in labels[index])
    def take(index):
        validation.add(index)
        covered.update(labels[index])
        for name in labels[index]:
            remaining[name] -= 1
    for name in sorted(remaining, key=lambda name: (remaining[name], name)):
        if name in covered:
            continue
        candidates = [i for i in ordered if name in labels[i] and safe(i)]
        if not candidates:
            raise ValueError('無法自動切分並保留各類別，請自行整理 train／val 子資料夾')
        take(max(candidates, key=lambda i: len(labels[i] - covered)))
    desired = max(1, len(rows) - math.floor(len(rows) * ratio + .5))
    for index in ordered:
        if len(validation) >= desired:
            break
        if safe(index) and len(validation) < len(rows) - 1:
            take(index)
    for index, row in enumerate(rows):
        row['split'] = 'validation' if index in validation else 'train'


def import_yolo_folders(form, directory):
    images = folder_files(form, 'images', IMAGE_EXTENSIONS)
    labels = folder_files(form, 'labels', {'.txt'})
    if sum(file.size or 0 for file in [*images.values(), *labels.values()]) > MAX_BYTES:
        raise HTTPException(413, '單次資料集上傳上限 256 MB')
    missing, extra = images.keys() - labels.keys(), labels.keys() - images.keys()
    if missing:
        raise ValueError(f'缺少同名標註：{sorted(missing)[0]}.txt；無物件圖片也請提供空白 TXT')
    if extra:
        raise ValueError(f'標註找不到同名圖片：{sorted(extra)[0]}.txt')
    try:
        names = json.loads(form.get('class_names', '{}'))
        ratio = float(form.get('train_ratio', '.8'))
        seed = int(form.get('seed', '0'))
    except (ValueError, TypeError) as exc:
        raise ValueError('類別名稱或切分設定格式錯誤') from exc
    if not isinstance(names, dict) or not names or len(names) > 100:
        raise ValueError('請提供類別編號與名稱（最多 100 類）')
    if any(not isinstance(key, str) or not key.isascii() or not key.isdigit() or str(int(key)) != key for key in names):
        raise ValueError('類別編號必須是從 0 起的整數')
    names = {key: _class_name(value) for key, value in names.items()}
    if len(set(names.values())) != len(names):
        raise ValueError('不同類別編號不得使用相同名稱')
    if not math.isfinite(ratio) or not .05 <= ratio <= .95:
        raise ValueError('訓練集比例必須介於 5% 到 95%')
    rows = []
    for index, key in enumerate(sorted(images)):
        raw = labels[key].file.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise HTTPException(413, '單一標註檔案上限 1 MB')
        try:
            text = raw.decode('utf-8-sig')
        except UnicodeError as exc:
            raise ValueError(f'{key}.txt 必須為 UTF-8 文字') from exc
        boxes = []
        for line_number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f'{key}.txt 第 {line_number} 行須有 5 個欄位：類別編號、中心 x/y、寬/高')
            if fields[0] not in names:
                raise ValueError(f'{key}.txt 的類別編號 {fields[0]} 尚未設定名稱')
            try:
                cx, cy, w, h = map(float, fields[1:])
                box = _box({'label': names[fields[0]], 'x': cx - w / 2, 'y': cy - h / 2, 'w': w, 'h': h})
            except (ValueError, TypeError) as exc:
                raise ValueError(f'{key}.txt 第 {line_number} 行物件框無效，座標須為 0–1 且位於圖片內') from exc
            boxes.append(box)
        prefix = key.split('/')[0] if '/' in key else ''
        if prefix == 'test':
            raise ValueError('test 圖片不能用於訓練，請只上傳 train／val 圖片')
        split = 'train' if prefix == 'train' else 'validation' if prefix in ('val', 'valid', 'validation') else None
        rows.append({'source': key, 'image_path': f'image_{index:08d}.png', 'split': split, 'target': {'boxes': boxes}})
    split_rows(rows, ratio, seed)
    by_split = {split: {box['label'] for row in rows if row['split'] == split for box in row['target']['boxes']} for split in ('train', 'validation')}
    if not by_split['train'] or by_split['train'] != by_split['validation']:
        raise ValueError('每個物件類別都必須出現在訓練集與驗證集')
    seen = set()
    for row in rows:
        digest = persist_image(images[row['source']], directory / row['image_path'])
        if digest in seen:
            raise ValueError('資料集含重複圖片，請移除重複內容再上傳')
        seen.add(digest)
        del row['source']
    (directory / 'dataset.json').write_text(json.dumps({'samples': rows}, ensure_ascii=False), encoding='utf-8')
    return {'name': 'YOLO 圖片與標註資料集', 'image_count': len(rows),
            'train_count': sum(row['split'] == 'train' for row in rows),
            'validation_count': sum(row['split'] == 'validation' for row in rows)}
