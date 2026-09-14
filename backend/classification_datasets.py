"""Project-local, immutable folder imports for classification training."""
import hashlib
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
    counts = {}
    for row in body['samples']:
        name = row['target']['classification_label']
        counts[name] = counts.get(name, 0) + 1
    return {'id': dataset_id, 'name': body['name'], 'image_count': len(body['samples']),
            'classes': dict(sorted(counts.items()))}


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
        async with request.form(max_files=MAX_FILES, max_fields=10) as form:
            files = form.getlist('files')
            if not 1 <= len(files) <= MAX_FILES or any(not isinstance(f, UploadFile) for f in files):
                raise ValueError('請選取含有分類子資料夾的資料集（最多 10000 張圖片）')
            rows, seen, roots = [], set(), set()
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
                label = _class_name(parts[1])
                total_bytes += file.size or 0
                if total_bytes > MAX_BYTES:
                    raise HTTPException(413, '單次資料集上傳上限 256 MB')
                filename = f'{len(rows):08d}.png'
                digest = await run_in_threadpool(persist_image, file, temporary / filename)
                if digest in seen:
                    raise ValueError(f'資料集含有重複圖片：{raw}；請移除重複樣本後再上傳')
                seen.add(digest)
                rows.append({'image_path': filename, 'target': {'classification_label': label}})
        body = {'format': 'classification_folders_v1', 'name': next(iter(roots), ''), 'samples': rows}
        result = summary(body, dataset_id)
        if len(result['classes']) < 2:
            raise ValueError('分類訓練至少需要兩個含有圖片的類別子資料夾')
        for name, count in result['classes'].items():
            if count < 2:
                raise ValueError(f'類別「{name}」至少 2 張不同圖片，才能切分訓練集與驗證集')
        (temporary / 'dataset.json').write_text(json.dumps(body, ensure_ascii=False), encoding='utf-8')
        temporary.rename(parent / dataset_id)
        return result
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
