"""Import selected supervised JSON manifests and optional companion images."""
import json
from pathlib import Path, PurePosixPath
import shutil
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from .classification_datasets import MAX_BYTES, MAX_FILES, persist_image
from .flow_data import external_training_samples
from .yolo_datasets import import_yolo_folders

router = APIRouter()
api = None


def register(app, module):
    global api
    api = module
    app.include_router(router)


def relative_path(value):
    value = value.replace('\\', '/')
    parts = [part for part in value.split('/') if part != '.']
    if not parts or any(p in ('', '..') or ':' in p or any(ord(c) < 32 for c in p) for p in parts):
        raise ValueError('JSON 圖片相對路徑無效；請使用資料夾內的路徑')
    return '/'.join(parts)


def import_manifest(form, directory, method):
    file = form.get('file')
    if not isinstance(file, UploadFile) or not (file.filename or '').lower().endswith('.json'):
        raise ValueError('請選擇訓練資料集 JSON 檔案')
    raw = file.file.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024:
        raise HTTPException(413, 'JSON 檔案上限 2 MB')
    try:
        body = json.loads(raw.decode('utf-8-sig'))
    except (ValueError, UnicodeError) as exc:
        raise ValueError('無法讀取訓練資料集 JSON') from exc
    rows = body.get('samples') if isinstance(body, dict) else None
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_FILES:
        raise ValueError('JSON 須包含 1 到 10000 筆 samples')
    if body.get('format') == 'classification_folders_v1':
        raise ValueError('請使用含明確 train／validation 分組的 JSON，或直接上傳分類資料夾')
    assets = {}
    total = len(raw)
    for image in form.getlist('images'):
        if not isinstance(image, UploadFile):
            raise ValueError('圖片上傳格式錯誤')
        key = relative_path(image.filename or '')
        parts = key.split('/')
        if len(parts) < 2:
            raise ValueError('請選取 JSON 所在的圖片資料夾')
        key = '/'.join(parts[1:])
        if key in assets:
            raise ValueError('圖片資料夾含重複路徑')
        assets[key] = image
        total += image.size or 0
    if total > MAX_BYTES:
        raise HTTPException(413, '單次資料集上傳上限 256 MB')
    copied = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('image_path'), str):
            raise ValueError('JSON samples 每筆必須提供 image_path')
        source = row['image_path']
        if Path(source).is_absolute():
            # Explicit workstation paths retain the existing trusted-local-file
            # contract. Relative browser paths require the companion directory.
            continue
        key = relative_path(source)
        if key not in assets:
            raise ValueError(f'找不到 {key}；請一併選取 JSON 所在的圖片資料夾')
        if key not in copied:
            target = f'image_{len(copied):08d}.png'
            persist_image(assets[key], directory / target)
            copied[key] = target
        row['image_path'] = copied[key]
    manifest = directory / 'dataset.json'
    manifest.write_text(json.dumps(body, ensure_ascii=False), encoding='utf-8')
    samples = external_training_samples(str(manifest), method)
    return {'name': PurePosixPath((file.filename or '').replace('\\', '/')).name,
            'image_count': len(samples)}


@router.post('/api/projects/{pid}/training-image-check')
async def check_image(pid, request: Request):
    # Browsers cannot decode TIFF reliably; validate without persisting a copy.
    api.load_project(pid)
    async with request.form(max_files=1, max_fields=0) as form:
        file = form.get('file')
        if not isinstance(file, UploadFile):
            raise ValueError('請選擇要檢查的圖片')
        image = await run_in_threadpool(lambda: api.decode_image(file.file.read(12 * 1024 * 1024 + 1)))
        return {'width': image.shape[1], 'height': image.shape[0]}


@router.post('/api/projects/{pid}/training-datasets/{method}')
async def upload(pid, method: Literal['classifier', 'detector'], request: Request):
    api.load_project(pid)
    identifier = api.uid()
    parent = api.project_dir(pid) / 'training-datasets'
    temporary = parent / f'.pending-{identifier}'
    temporary.mkdir(parents=True)
    try:
        async with request.form(max_files=MAX_FILES * 2 + 1, max_fields=10) as form:
            if form.get('format') == 'yolo_folders':
                if method != 'detector':
                    raise ValueError('YOLO 標註資料夾僅適用於物件偵測')
                result = await run_in_threadpool(import_yolo_folders, form, temporary)
            else:
                result = await run_in_threadpool(import_manifest, form, temporary, method)
        final = parent / identifier
        temporary.rename(final)
        return {**result, 'dataset_path': str(final / 'dataset.json')}
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
