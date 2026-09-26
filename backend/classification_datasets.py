"""Project-local, immutable folder imports for classification training."""
import hashlib
import csv
import io
import json
from pathlib import PurePosixPath
import re
import shutil

import cv2
from fastapi import APIRouter, HTTPException, Request
from starlette.datastructures import UploadFile
from starlette.concurrency import run_in_threadpool

from .training_data import _class_name

router = APIRouter()
api = None
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'}
MAX_FILES = 10000
MAX_BYTES = 256 * 1024 * 1024


def register(app, module):
    global api
    api = module
    app.include_router(router)


def dataset_manifest(pid, dataset_id):
    api.load_project(pid)
    if not re.fullmatch(r'[0-9a-f]{32}', dataset_id):
        raise HTTPException(404, '找不到分類訓練資料集')
    path = api.project_dir(pid) / 'classification-datasets' / dataset_id / 'dataset.json'
    if not path.is_file():
        raise HTTPException(404, '找不到分類訓練資料集')
    return path


def summary(body, dataset_id):
    counts, splits = {}, {}
    for row in body['samples']:
        name = row['target']['classification_label']
        counts[name] = counts.get(name, 0) + 1
        if row.get('split') in ('train', 'validation'):
            splits.setdefault(name, {'train': 0, 'validation': 0})[row['split']] += 1
    return {'id': dataset_id, 'name': body['name'], 'image_count': len(body['samples']),
            'classes': dict(sorted(counts.items())),
            'split_counts': dict(sorted(splits.items())),
            'train_count': sum(row['train'] for row in splits.values()) if splits else None,
            'validation_count': sum(row['validation'] for row in splits.values()) if splits else None,
            'split_source': 'folders' if body.get('format') == 'classification_split_folders_v1' else 'automatic',
            'excluded_test_images': body.get('excluded_test_images', 0)}


@router.get('/api/projects/{pid}/classification-datasets/{dataset_id}')
def detail(pid, dataset_id):
    body = json.loads(dataset_manifest(pid, dataset_id).read_text(encoding='utf-8'))
    return summary(body, dataset_id)


def persist_image(file, target):
    """Decode and write off the API event loop, with a bounded input read."""
    image = api.decode_image(file.file.read(12 * 1024 * 1024 + 1))
    digest = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
    success, encoded = cv2.imencode('.png', image)
    if not success:
        raise ValueError('無法保存訓練圖片')
    encoded.tofile(target)
    return digest


def import_classification_csv(form, directory):
    from .training_datasets import relative_path
    file = form.get('labels')
    if not isinstance(file, UploadFile) or not (file.filename or '').lower().endswith('.csv'):
        raise ValueError('請選擇 Label 匯出的 labels.csv')
    raw = file.file.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024:
        raise HTTPException(413, '分類標註 CSV 上限 2 MB')
    try:
        reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''), strict=True)
        if reader.fieldnames != ['image_path', 'class_id', 'class_name']:
            raise ValueError('請使用影像分類 labels.csv，欄位須為 image_path,class_id,class_name；正常／異常 CSV 不適用')
        annotations = []
        ids, names, paths = {}, {}, set()
        for row in reader:
            if len(annotations) >= MAX_FILES:
                raise ValueError('CSV 最多 10000 筆標註')
            if None in row or any(value is None for value in row.values()):
                raise ValueError('CSV 欄位數量不正確')
            path = relative_path(row['image_path'])
            name = _class_name(row['class_name'])
            if not re.fullmatch(r'0|[1-9][0-9]*', row['class_id']):
                raise ValueError('CSV class_id 必須為非負整數')
            identifier = int(row['class_id'])
            if path in paths:
                raise ValueError(f'CSV 圖片路徑重複：{path}')
            if ids.get(identifier, name) != name or names.get(name, identifier) != identifier:
                raise ValueError('CSV 類別編號與名稱必須一對一對應')
            ids[identifier], names[name] = name, identifier
            paths.add(path)
            annotations.append((path, name))
    except (UnicodeError, csv.Error) as exc:
        raise ValueError('無法讀取分類 CSV，請使用 UTF-8 編碼') from exc
    if not annotations:
        raise ValueError('CSV 沒有已標註的圖片')
    files = form.getlist('files')
    if not 1 <= len(files) <= MAX_FILES:
        raise ValueError('請選擇原圖片資料夾，最多 10000 張圖片')
    assets, aliases, roots = {}, {}, set()
    total = len(raw)
    for image in files:
        if not isinstance(image, UploadFile):
            raise ValueError('圖片上傳格式不正確')
        path = relative_path(image.filename or '')
        if PurePosixPath(path).suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f'不支援的圖片格式：{path}')
        if path in assets:
            raise ValueError(f'圖片路徑重複：{path}')
        parts = path.split('/')
        if len(parts) < 2:
            raise ValueError('請選擇完整的原圖片資料夾')
        roots.add(parts[0])
        assets[path] = image
        aliases['/'.join(parts[1:])] = path
        total += image.size or 0
    if len(roots) != 1:
        raise ValueError('請一次選擇同一個原圖片根資料夾')
    if total > MAX_BYTES:
        raise HTTPException(413, 'CSV 與圖片合計上限 256 MB')
    rows, used, hashes = [], set(), set()
    for path, name in annotations:
        candidates = {key for key in (path, aliases.get(path)) if key in assets}
        if not candidates:
            raise ValueError(f'找不到標註圖片：{path}；請選擇原圖片資料夾並保留相對目錄')
        if len(candidates) != 1:
            raise ValueError(f'圖片路徑配對不明確：{path}；請確認根資料夾')
        key = candidates.pop()
        if key in used:
            raise ValueError(f'同一張圖片被重複標註：{path}')
        used.add(key)
        target = f'{len(rows):08d}.png'
        digest = persist_image(assets[key], directory / target)
        if digest in hashes:
            raise ValueError(f'資料集含有重複圖片：{path}')
        hashes.add(digest)
        rows.append({'image_path': target, 'target': {'classification_label': name}})
    return {'format': 'classification_folders_v1', 'name': 'Label 分類 CSV',
            'source_format': 'classification_csv', 'samples': rows}


def finish_import(body, dataset_id, temporary, parent):
    result = summary(body, dataset_id)
    if len(result['classes']) < 2:
        raise ValueError('分類訓練至少需要兩個含有圖片的類別子資料夾或 CSV 類別')
    for name, count in result['classes'].items():
        if body.get('format') == 'classification_split_folders_v1':
            splits = {row['split'] for row in body['samples']
                      if row['target']['classification_label'] == name}
            if splits != {'train', 'validation'}:
                raise ValueError(f'類別「{name}」需要同時出現在 train 與 val／validation；不會挪用 test')
        if count < 2:
            raise ValueError(f'類別「{name}」至少 2 張不同圖片，才能切分訓練集與驗證集')
    (temporary / 'dataset.json').write_text(json.dumps(body, ensure_ascii=False), encoding='utf-8')
    temporary.rename(parent / dataset_id)
    return result


@router.post('/api/projects/{pid}/classification-datasets')
async def upload(pid, request: Request):
    api.load_project(pid)
    dataset_id = api.uid()
    parent = api.project_dir(pid) / 'classification-datasets'
    temporary = parent / f'.pending-{dataset_id}'
    temporary.mkdir(parents=True)
    try:
        # Browser directory selection sends relative paths as filenames. Never
        # use these user-supplied paths for files on disk.
        async with request.form(max_files=MAX_FILES + 1, max_fields=10) as form:
            if form.get('format') == 'classification_csv':
                body = await run_in_threadpool(import_classification_csv, form, temporary)
                return await run_in_threadpool(finish_import, body, dataset_id, temporary, parent)
            files = form.getlist('files')
            if not 1 <= len(files) <= MAX_FILES or any(not isinstance(f, UploadFile) for f in files):
                raise ValueError('請選取含有分類子資料夾的資料集（最多 10000 張圖片）')
            rows, seen, roots = [], set(), set()
            layouts = set()
            excluded_test_images = 0
            total_bytes = 0
            for file in files:
                raw = (file.filename or '').replace('\\', '/')
                parts = raw.split('/')
                if any(p in ('', '.', '..') or any(ord(c) < 32 for c in p) for p in parts):
                    raise ValueError('資料集相對路徑無效')
                path = PurePosixPath(raw)
                if any(p.startswith('.') for p in parts) or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                if len(parts) < 3:
                    raise ValueError('圖片必須放在資料集的分類子資料夾內，例如 資料集/正常/圖片.jpg')
                roots.add(parts[0])
                if len(roots) != 1:
                    raise ValueError('請一次選取同一個資料集根資料夾')
                total_bytes += file.size or 0
                if total_bytes > MAX_BYTES:
                    raise HTTPException(413, '單次資料集上傳上限 256 MB')
                split_name = parts[1].lower()
                split_layout = split_name in ('train', 'val', 'validation', 'test')
                layouts.add(split_layout)
                if len(layouts) > 1:
                    raise ValueError('不可混合分類資料夾與 train／val／test 分組；請使用 資料集/類別/圖片 或 資料集/train/類別/圖片')
                if split_layout:
                    if len(parts) < 4:
                        raise ValueError('分組圖片須放在類別資料夾，例如 資料集/train/正常/圖片.jpg')
                    if split_name == 'test':
                        excluded_test_images += 1
                        continue
                    split = 'train' if split_name == 'train' else 'validation'
                    label = _class_name(parts[2])
                else:
                    split = None
                    label = _class_name(parts[1])
                filename = f'{len(rows):08d}.png'
                digest = await run_in_threadpool(persist_image, file, temporary / filename)
                if digest in seen:
                    raise ValueError(f'資料集含有重複圖片：{raw}；請移除重複樣本後再上傳')
                seen.add(digest)
                row = {'image_path': filename, 'target': {'classification_label': label}}
                if split is not None:
                    row['split'] = split
                rows.append(row)
        body = {'format': 'classification_split_folders_v1' if True in layouts else 'classification_folders_v1',
                'name': next(iter(roots), ''), 'samples': rows, 'excluded_test_images': excluded_test_images}
        return await run_in_threadpool(finish_import, body, dataset_id, temporary, parent)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
