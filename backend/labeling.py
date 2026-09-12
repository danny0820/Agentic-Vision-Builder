"""Independent image annotation datasets; no inspection project state is used."""

from contextlib import contextmanager
import io
import json
import lzma
from pathlib import PurePosixPath
import re
import stat
import tempfile
import time
from typing import Literal
from urllib.parse import quote
import uuid
import warnings
import zipfile
import zlib

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool


MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_UPLOAD_BYTES = 256 * 1024 * 1024
MAX_EXPANDED_BYTES = 512 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_UPLOAD_FILES = 2000
MAX_DATASET_IMAGES = 10000
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}
IMAGE_FORMATS = {'PNG', 'JPEG', 'BMP', 'WEBP', 'TIFF'}


class LabelRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def validate_request(request):
            try:
                return await handler(request)
            except RequestValidationError as exc:
                # Do not echo invalid numeric input: nonstandard JSON NaN is
                # accepted by Python's parser but cannot be JSON-serialized.
                message = '; '.join(
                    f'{".".join(str(part) for part in error["loc"])}: {error["msg"]}'
                    for error in exc.errors())
                raise HTTPException(422, message) from exc

        return validate_request


class Box(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    class_id: int = Field(ge=0, strict=True)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)

    @model_validator(mode='after')
    def inside_image(self):
        if self.x + self.w > 1 + 1e-9 or self.y + self.h > 1 + 1e-9:
            raise ValueError('標註框必須在圖片範圍內')
        return self


def clean_name(value):
    value = value.strip()
    if not value or any(ord(char) < 32 for char in value):
        raise ValueError('名稱不能空白或包含控制字元')
    return value


def clean_classes(values):
    values = [clean_name(value) for value in values]
    if any(len(value) > 100 for value in values) or len(set(values)) != len(values):
        raise ValueError('類別名稱不得重複，且每個名稱最多 100 字')
    return values


class CreateDataset(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(min_length=1, max_length=100)
    mode: Literal['detection', 'binary']
    classes: list[str] = Field(default_factory=list, max_length=256)

    _name = field_validator('name')(clean_name)
    _classes = field_validator('classes')(clean_classes)


class UpdateDataset(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str | None = Field(default=None, min_length=1, max_length=100)
    classes: list[str] | None = Field(default=None, max_length=256)

    @field_validator('name')
    @classmethod
    def name_value(cls, value):
        return None if value is None else clean_name(value)

    @field_validator('classes')
    @classmethod
    def class_values(cls, value):
        return None if value is None else clean_classes(value)


class Annotation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    boxes: list[Box] = Field(default_factory=list, max_length=2000)
    label: Literal['normal', 'anomaly'] | None = None
    reviewed: bool


def safe_upload_name(name):
    name = (name or '').replace('\\', '/')
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or any(part == '..' for part in path.parts)
            or re.match(r'^[a-zA-Z]:', name) or ':' in name
            or any(ord(char) < 32 for char in name) or len(name) > 1000):
        raise ValueError('不安全的檔案路徑')
    return str(path)


def canonical_image(payload):
    if len(payload) > MAX_IMAGE_BYTES:
        raise ValueError('圖片超過大小上限')
    with warnings.catch_warnings():
        warnings.simplefilter('error', Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(payload)) as source:
            if source.format not in IMAGE_FORMATS:
                raise ValueError('不支援的圖片格式')
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ValueError('圖片超過像素上限')
            source.load()
            image = ImageOps.exif_transpose(source).convert('RGB')
            output = io.BytesIO()
            image.save(output, format='PNG')
            return output.getvalue(), image.width, image.height


def register(app, api):
    router = APIRouter(prefix='/api/labels/datasets', tags=['labeling'], route_class=LabelRoute)

    @contextmanager
    def db():
        # Resolve api.ROOT through its database helper on each request so tests
        # and separate service instances never share annotation persistence.
        with api.db() as connection:
            connection.executescript('''
                CREATE TABLE IF NOT EXISTS label_datasets(
                    id TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS label_images(
                    id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL,
                    name TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
                    boxes TEXT NOT NULL, label TEXT, reviewed INTEGER NOT NULL DEFAULT 0,
                    removed INTEGER NOT NULL DEFAULT 0);
                CREATE INDEX IF NOT EXISTS idx_label_images_dataset
                    ON label_images(dataset_id, removed);
            ''')
            yield connection

    def dataset_row(connection, did):
        row = connection.execute('SELECT body FROM label_datasets WHERE id=?', (did,)).fetchone()
        if row is None:
            raise HTTPException(404, '找不到標註資料集')
        dataset = json.loads(row['body'])
        if dataset.get('deleted_at'):
            raise HTTPException(404, '此標註資料集已刪除')
        return dataset

    def image_row(connection, did, iid):
        dataset_row(connection, did)
        row = connection.execute(
            'SELECT * FROM label_images WHERE dataset_id=? AND id=? AND removed=0',
            (did, iid)).fetchone()
        if row is None:
            raise HTTPException(404, '找不到標註圖片')
        return row

    def serialize_image(row):
        return {'id': row['id'], 'name': row['name'], 'width': row['width'],
                'height': row['height'], 'boxes': json.loads(row['boxes']),
                'label': row['label'], 'reviewed': bool(row['reviewed']),
                'url': f'/api/labels/datasets/{row["dataset_id"]}/images/{row["id"]}/file'}

    def dataset_detail(connection, did, include_images=True):
        dataset = dataset_row(connection, did)
        counts = connection.execute(
            'SELECT COUNT(*) AS images, COALESCE(SUM(reviewed),0) AS labeled '
            'FROM label_images WHERE dataset_id=? AND removed=0', (did,)).fetchone()
        result = {key: dataset[key] for key in ('id', 'name', 'mode', 'classes', 'created')}
        result.update(image_count=counts['images'], labeled_count=counts['labeled'])
        if include_images:
            result['images'] = [serialize_image(row) for row in connection.execute(
                'SELECT * FROM label_images WHERE dataset_id=? AND removed=0 ORDER BY rowid', (did,))]
        return result

    @router.get('')
    def list_datasets():
        with db() as connection:
            ids = [row['id'] for row in connection.execute(
                "SELECT id FROM label_datasets WHERE json_extract(body,'$.deleted_at') IS NULL ORDER BY rowid DESC")]
            return [dataset_detail(connection, did, False) for did in ids]

    @router.post('')
    def create_dataset(body: CreateDataset):
        dataset = {'id': uuid.uuid4().hex, 'name': body.name, 'mode': body.mode,
                   'classes': body.classes if body.mode == 'detection' else [], 'created': time.time()}
        with db() as connection:
            connection.execute('INSERT INTO label_datasets VALUES(?,?)',
                               (dataset['id'], json.dumps(dataset, ensure_ascii=False)))
            return dataset_detail(connection, dataset['id'])

    @router.get('/{did}')
    def get_dataset(did: str):
        with db() as connection:
            return dataset_detail(connection, did)

    @router.put('/{did}')
    def update_dataset(did: str, body: UpdateDataset):
        with db() as connection:
            dataset = dataset_row(connection, did)
            if body.name is not None:
                dataset['name'] = body.name
            if body.classes is not None:
                if dataset['mode'] != 'detection' and body.classes:
                    raise HTTPException(422, '正常／異常資料集不使用物件類別')
                rows = connection.execute(
                    'SELECT boxes FROM label_images WHERE dataset_id=? AND removed=0', (did,))
                if any(box['class_id'] >= len(body.classes) for row in rows for box in json.loads(row['boxes'])):
                    raise HTTPException(422, '無法刪除已有標註使用的類別；類別編號必須保留')
                dataset['classes'] = body.classes
            connection.execute('UPDATE label_datasets SET body=? WHERE id=?',
                               (json.dumps(dataset, ensure_ascii=False), did))
            return dataset_detail(connection, did)

    @router.delete('/{did}')
    def delete_dataset(did: str):
        with db() as connection:
            dataset = dataset_row(connection, did)
            dataset['deleted_at'] = time.time()
            connection.execute('UPDATE label_datasets SET body=? WHERE id=?',
                               (json.dumps(dataset, ensure_ascii=False), did))
        return {'deleted': did}

    def import_file(did, name, payload, warning_list):
        try:
            name = safe_upload_name(name)
            suffix = PurePosixPath(name).suffix.lower()
            if suffix not in IMAGE_EXTENSIONS:
                reason = '現有標註與中繼資料未匯入' if suffix in {'.txt', '.yaml', '.yml', '.json', '.xml'} else '不支援的檔案類型'
                raise ValueError(reason)
            image, width, height = canonical_image(payload)
            iid = uuid.uuid4().hex
            with db() as connection:
                dataset_row(connection, did)
                count = connection.execute(
                    'SELECT COUNT(*) FROM label_images WHERE dataset_id=? AND removed=0', (did,)).fetchone()[0]
                if count >= MAX_DATASET_IMAGES:
                    raise ValueError('資料集已達圖片數量上限')
                directory = api.ROOT / 'labeling' / did
                directory.mkdir(parents=True, exist_ok=True)
                target = directory / f'{iid}.png'
                target.write_bytes(image)
                try:
                    connection.execute('INSERT INTO label_images VALUES(?,?,?,?,?,?,?,?,?)',
                                       (iid, did, name, width, height, '[]', None, 0, 0))
                except Exception:
                    target.unlink(missing_ok=True)
                    raise
            return 1
        except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError,
                Image.DecompressionBombWarning) as exc:
            warning_list.append(f'{name}: {str(exc) or "無法讀取圖片"}')
            return 0

    def import_archive(did, filename, payload, warning_list, budget):
        imported = 0
        try:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                entries = archive.infolist()
                if len(entries) > MAX_UPLOAD_FILES * 3:
                    raise ValueError('ZIP 內的檔案項目過多')
                for entry in entries:
                    if entry.is_dir():
                        continue
                    if budget['files'] >= MAX_UPLOAD_FILES:
                        warning_list.append(f'{filename}: 已達單次上傳檔案數量上限')
                        break
                    budget['files'] += 1
                    try:
                        name = safe_upload_name(entry.filename)
                        if stat.S_ISLNK(entry.external_attr >> 16):
                            raise ValueError('不支援 ZIP 內的符號連結')
                        if entry.file_size > MAX_IMAGE_BYTES:
                            raise ValueError('檔案超過大小上限')
                        if budget['expanded'] + entry.file_size > MAX_EXPANDED_BYTES:
                            warning_list.append(f'{filename}: ZIP 解壓縮內容超過大小上限')
                            break
                        with archive.open(entry) as source:
                            content = source.read(MAX_IMAGE_BYTES + 1)
                        budget['expanded'] += len(content)
                        imported += import_file(did, name, content, warning_list)
                    except (ValueError, OSError, RuntimeError, EOFError, zipfile.BadZipFile,
                            zlib.error, lzma.LZMAError, NotImplementedError) as exc:
                        warning_list.append(f'{entry.filename}: {str(exc) or "無法讀取 ZIP 項目"}')
        except (ValueError, OSError, RuntimeError, EOFError, zipfile.BadZipFile,
                zlib.error, lzma.LZMAError, NotImplementedError) as exc:
            warning_list.append(f'{filename}: 無法完整讀取 ZIP（{exc}）')
        return imported

    @router.post('/{did}/images')
    async def upload_images(did: str, files: list[UploadFile] = File(...)):
        with db() as connection:
            dataset_row(connection, did)
        warning_list = []
        imported = 0
        budget = {'files': 0, 'expanded': 0, 'upload': 0}
        try:
            for upload in files:
                filename = upload.filename or 'unnamed'
                if budget['files'] >= MAX_UPLOAD_FILES:
                    warning_list.append('已達單次上傳檔案數量上限')
                    break
                is_archive = PurePosixPath(filename.replace('\\', '/')).suffix.lower() == '.zip'
                per_file_limit = MAX_UPLOAD_BYTES if is_archive else MAX_IMAGE_BYTES
                remaining = min(per_file_limit, MAX_UPLOAD_BYTES - budget['upload'])
                if remaining <= 0:
                    warning_list.append('已達單次上傳總大小上限')
                    break
                payload = await upload.read(remaining + 1)
                budget['upload'] += len(payload)
                if len(payload) > remaining:
                    warning_list.append(f'{filename}: 檔案或單次上傳總大小超過上限')
                    continue
                if is_archive:
                    imported += await run_in_threadpool(import_archive, did, filename, payload, warning_list, budget)
                else:
                    budget['files'] += 1
                    imported += await run_in_threadpool(import_file, did, filename, payload, warning_list)
        finally:
            for upload in files:
                await upload.close()
        with db() as connection:
            result = dataset_detail(connection, did)
        if len(warning_list) > 100:
            warning_list = warning_list[:100] + [f'另有 {len(warning_list) - 100} 個檔案未匯入']
        return {**result, 'imported': imported, 'warnings': warning_list}

    @router.put('/{did}/images/{iid}')
    def save_annotation(did: str, iid: str, body: Annotation):
        with db() as connection:
            dataset = dataset_row(connection, did)
            image_row(connection, did, iid)
            if dataset['mode'] == 'detection':
                if body.label is not None:
                    raise HTTPException(422, '物件偵測標註請使用物件框')
                if any(box.class_id >= len(dataset['classes']) for box in body.boxes):
                    raise HTTPException(422, '標註框使用了不存在的類別')
            else:
                if body.boxes:
                    raise HTTPException(422, '正常／異常分類不能包含物件框')
                if body.reviewed and body.label is None:
                    raise HTTPException(422, '請先選擇正常或異常')
            connection.execute(
                'UPDATE label_images SET boxes=?,label=?,reviewed=? WHERE dataset_id=? AND id=?',
                (json.dumps([box.model_dump() for box in body.boxes], allow_nan=False),
                 body.label, int(body.reviewed), did, iid))
            return serialize_image(image_row(connection, did, iid))

    @router.get('/{did}/images/{iid}/file')
    def get_image(did: str, iid: str):
        with db() as connection:
            image_row(connection, did, iid)
        path = api.ROOT / 'labeling' / did / f'{iid}.png'
        if not path.is_file():
            raise HTTPException(404, '找不到標註圖片檔案')
        return FileResponse(path, media_type='image/png')

    @router.delete('/{did}/images/{iid}')
    def delete_image(did: str, iid: str):
        with db() as connection:
            image_row(connection, did, iid)
            connection.execute('UPDATE label_images SET removed=1 WHERE dataset_id=? AND id=?', (did, iid))
        return {'deleted': iid}

    @router.get('/{did}/export')
    def export_dataset(did: str):
        with db() as connection:
            dataset = dataset_row(connection, did)
            images = [dict(row) for row in connection.execute(
                'SELECT * FROM label_images WHERE dataset_id=? AND removed=0 AND reviewed=1 ORDER BY rowid', (did,))]
        if not images:
            raise HTTPException(422, '請先完成至少一張圖片的標註')
        output = tempfile.SpooledTemporaryFile(max_size=32 * 1024 * 1024)
        try:
            with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
                for image in images:
                    stem = re.sub(r'[^\w.-]+', '_', PurePosixPath(image['name']).stem).strip('.')[:100] or 'image'
                    stem = f'{stem}_{image["id"]}'
                    path = api.ROOT / 'labeling' / did / f'{image["id"]}.png'
                    if not path.is_file():
                        raise HTTPException(409, f'圖片檔案遺失，請重新上傳：{image["name"]}')
                    if dataset['mode'] == 'detection':
                        archive.write(path, f'images/{stem}.png')
                        lines = []
                        for box in json.loads(image['boxes']):
                            lines.append(f'{box["class_id"]} {box["x"] + box["w"] / 2:.10f} '
                                         f'{box["y"] + box["h"] / 2:.10f} {box["w"]:.10f} {box["h"]:.10f}')
                        archive.writestr(f'labels/{stem}.txt', '\n'.join(lines) + ('\n' if lines else ''))
                    else:
                        archive.write(path, f'{image["label"]}/{stem}.png')
                if dataset['mode'] == 'detection':
                    archive.writestr('classes.txt', '\n'.join(dataset['classes']) + ('\n' if dataset['classes'] else ''))
                    archive.writestr('data.yaml', json.dumps({
                        'nc': len(dataset['classes']),
                        'names': {index: name for index, name in enumerate(dataset['classes'])},
                    }, ensure_ascii=False, indent=2))
                    archive.writestr('README.txt', 'YOLO labels: class_id center_x center_y width height (normalized 0..1).\n'
                                     'Only reviewed images are included. Empty labels mean reviewed images without objects.\n'
                                     'Choose independent train/validation splits and add their paths to data.yaml before training.\n')
                archive.writestr('manifest.json', json.dumps({
                    'name': dataset['name'], 'mode': dataset['mode'], 'classes': dataset['classes'],
                    'image_count': len(images), 'images': [
                        {'id': image['id'], 'original_name': image['name']} for image in images],
                }, ensure_ascii=False, indent=2))
            output.seek(0)
        except Exception:
            output.close()
            raise

        def chunks():
            try:
                while chunk := output.read(1024 * 1024):
                    yield chunk
            finally:
                output.close()

        filename = quote(f'{dataset["name"]}-labelled.zip', safe='')
        return StreamingResponse(chunks(), media_type='application/zip', headers={
            'Content-Disposition': f"attachment; filename=labelled-dataset.zip; filename*=UTF-8''{filename}",
            'Cache-Control': 'no-store',
        })

    app.include_router(router)
