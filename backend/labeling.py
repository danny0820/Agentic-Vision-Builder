"""Independent image annotation datasets; no inspection project state is used."""

from contextlib import contextmanager
import io
import csv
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


def classification_classes(values):
    values = clean_classes(values)
    if not values:
        raise ValueError('影像分類至少需要一個類別')
    reserved = {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}
    if any(value in ('.', '..') or value.casefold() == 'manifest.json' or value.endswith('.')
           or any(char in value for char in '/\\:<>"|?*')
           or value.split('.')[0].upper() in reserved for value in values):
        raise ValueError('類別名稱將用於匯出資料夾，不能包含路徑符號、保留名稱或結尾句點')
    if len({value.casefold() for value in values}) != len(values):
        raise ValueError('類別名稱不能僅有大小寫差異')
    return values


class CreateDataset(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(min_length=1, max_length=100)
    mode: Literal['detection', 'classification', 'binary']
    classes: list[str] = Field(default_factory=list, max_length=256)

    _name = field_validator('name')(clean_name)
    _classes = field_validator('classes')(clean_classes)

    @model_validator(mode='after')
    def classification_names(self):
        if self.mode == 'classification':
            self.classes = classification_classes(self.classes)
        return self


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
    class_id: int | None = Field(default=None, ge=0, strict=True)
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


# Read helpers shared by the routes below and the Agent's read-only tools.

@contextmanager
def connect(api):
    """Database connection with the labeling tables ensured."""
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
                removed INTEGER NOT NULL DEFAULT 0, class_id INTEGER);
            CREATE INDEX IF NOT EXISTS idx_label_images_dataset
                ON label_images(dataset_id, removed);
        ''')
        if 'class_id' not in {row['name'] for row in connection.execute('PRAGMA table_info(label_images)')}:
            # Serialize migration across concurrent requests, then recheck.
            connection.execute('BEGIN IMMEDIATE')
            if 'class_id' not in {row['name'] for row in connection.execute('PRAGMA table_info(label_images)')}:
                connection.execute('ALTER TABLE label_images ADD COLUMN class_id INTEGER')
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
            'label': row['label'], 'class_id': row['class_id'], 'reviewed': bool(row['reviewed']),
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


def dataset_summaries(connection):
    """Every non-deleted dataset without its images, newest first."""
    ids = [row['id'] for row in connection.execute(
        "SELECT id FROM label_datasets WHERE json_extract(body,'$.deleted_at') IS NULL ORDER BY rowid DESC")]
    return [dataset_detail(connection, did, False) for did in ids]


def image_path(api, did, iid):
    return api.ROOT / 'labeling' / did / f'{iid}.png'


def register(app, api):
    router = APIRouter(prefix='/api/labels/datasets', tags=['labeling'], route_class=LabelRoute)

    def db():
        return connect(api)

    @router.get('')
    def list_datasets():
        with db() as connection:
            return dataset_summaries(connection)

    @router.post('')
    def create_dataset(body: CreateDataset):
        dataset = {'id': uuid.uuid4().hex, 'name': body.name, 'mode': body.mode,
                   'classes': body.classes if body.mode != 'binary' else [], 'created': time.time()}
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
                if dataset['mode'] == 'binary' and body.classes:
                    raise HTTPException(422, '正常／異常資料集不使用物件類別')
                if dataset['mode'] == 'classification':
                    try:
                        body.classes = classification_classes(body.classes)
                    except ValueError as exc:
                        raise HTTPException(422, str(exc)) from exc
                    used = connection.execute(
                        'SELECT class_id FROM label_images WHERE dataset_id=? AND removed=0 AND class_id IS NOT NULL',
                        (did,)).fetchall()
                    if any(row['class_id'] >= len(body.classes) for row in used):
                        raise HTTPException(422, '無法刪除已有圖片使用的類別；請保留類別編號或先重新標註')
                rows = connection.execute(
                    'SELECT boxes FROM label_images WHERE dataset_id=? AND removed=0', (did,)).fetchall()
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
                    connection.execute('INSERT INTO label_images(id,dataset_id,name,width,height,boxes,label,reviewed,removed) VALUES(?,?,?,?,?,?,?,?,?)',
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
            if dataset['mode'] != 'classification' and body.class_id is not None:
                raise HTTPException(422, '此標註模式不使用影像分類類別')
            if dataset['mode'] == 'classification':
                if body.boxes or body.label is not None:
                    raise HTTPException(422, '影像分類請使用自訂類別，不使用物件框或正常／異常標籤')
                if body.class_id is not None and body.class_id >= len(dataset['classes']):
                    raise HTTPException(422, '圖片使用了不存在的分類類別')
                if body.reviewed and body.class_id is None:
                    raise HTTPException(422, '請先選擇圖片類別')
            elif dataset['mode'] == 'detection':
                if body.label is not None:
                    raise HTTPException(422, '物件偵測標註請使用物件框')
                if any(box.class_id >= len(dataset['classes']) for box in body.boxes):
                    raise HTTPException(422, '標註框使用了不存在的類別')
            else:
                if body.boxes:
                    raise HTTPException(422, '正常／異常品質標註不能包含物件框')
                if body.reviewed and body.label is None:
                    raise HTTPException(422, '請先選擇正常或異常')
            connection.execute(
                'UPDATE label_images SET boxes=?,label=?,reviewed=?,class_id=? WHERE dataset_id=? AND id=?',
                (json.dumps([box.model_dump() for box in body.boxes], allow_nan=False),
                 body.label, int(body.reviewed), body.class_id, did, iid))
            return serialize_image(image_row(connection, did, iid))

    @router.get('/{did}/images/{iid}/file')
    def get_image(did: str, iid: str):
        with db() as connection:
            image_row(connection, did, iid)
        path = image_path(api, did, iid)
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
                entries = []
                used_paths = set()
                csv_output = io.StringIO(newline='')
                writer = csv.writer(csv_output)
                writer.writerow(['image_path', 'class_id', 'class_name'] if dataset['mode'] == 'classification'
                                else ['image_path', 'label'])
                for image in images:
                    # Preserve relative paths so downloaded labels match users' original images.
                    original = safe_upload_name(image['name'])
                    entry = {'id': image['id'], 'original_name': original,
                             'width': image['width'], 'height': image['height']}
                    if dataset['mode'] == 'detection':
                        label_path = f'labels/{PurePosixPath(original).with_suffix(".txt")}'
                        if label_path.casefold() in used_paths:
                            raise HTTPException(409, f'標註檔名重複：{original}；請將同名圖片放入不同資料夾或更名後重新匯入')
                        used_paths.add(label_path.casefold())
                        lines = []
                        for box in json.loads(image['boxes']):
                            lines.append(f'{box["class_id"]} {box["x"] + box["w"] / 2:.10f} '
                                         f'{box["y"] + box["h"] / 2:.10f} {box["w"]:.10f} {box["h"]:.10f}')
                        archive.writestr(label_path, '\n'.join(lines) + ('\n' if lines else ''))
                        entry['label_file'] = label_path
                    else:
                        if original.casefold() in used_paths:
                            raise HTTPException(409, f'圖片路徑重複：{original}；請更名或放入不同資料夾後重新匯入')
                        used_paths.add(original.casefold())
                        if dataset['mode'] == 'classification':
                            class_id = image['class_id']
                            if class_id is None or not 0 <= class_id < len(dataset['classes']):
                                raise HTTPException(409, '分類標註與類別清單不一致，請重新標註')
                            name = dataset['classes'][class_id]
                            writer.writerow([original, class_id, name])
                            entry.update(class_id=class_id, class_name=name)
                        else:
                            writer.writerow([original, image['label']])
                            entry['label'] = image['label']
                    entries.append(entry)
                if dataset['mode'] != 'binary':
                    archive.writestr('classes.txt', '\n'.join(dataset['classes']) + '\n')
                if dataset['mode'] == 'detection':
                    archive.writestr('data.yaml', json.dumps({
                        'nc': len(dataset['classes']),
                        'names': {index: name for index, name in enumerate(dataset['classes'])},
                    }, ensure_ascii=False, indent=2))
                    instructions = ('labels/ 中的 TXT 對應原圖片的相對路徑與同名檔案，未加上圖片 ID。\n'
                                    '格式：class_id center_x center_y width height（0–1 正規化座標）。\n'
                                    '空白 TXT 表示已確認沒有物件。請搭配原始圖片，保留相對目錄結構。\n'
                                    '座標以標註介面顯示的 EXIF 方向校正後圖片為準。\n'
                                    'workflow 可上傳原圖片與 YOLO 標註資料夾，並設定訓練／驗證比例。\n'
                                    '選擇圖片與標註資料夾時，兩者內部的相對路徑須一致；必要時選擇 labels/ 下對應的子資料夾。\n'
                                    '類別名稱依 classes.txt 的順序設定。\n')
                else:
                    archive.writestr('labels.csv', csv_output.getvalue().encode('utf-8-sig'))
                    instructions = ('labels.csv 以 image_path 對應原始圖片相對路徑。\n'
                                    + ('class_id 與 class_name 是自訂分類類別，並非正常／異常。\n'
                                       'workflow 分類訓練資料中選擇「使用 Label 標註 CSV＋原圖片」，上傳此 CSV 與原圖片資料夾。\n'
                                       '保留原圖片相對路徑，不必依類別整理資料夾；至少 2 類、每類 2 張不同圖片。\n'
                                       '訓練／驗證比例在 workflow 側邊欄設定。\n'
                                       if dataset['mode'] == 'classification' else 'label 為 normal 或 anomaly 品質標籤，不能作為分類 CSV 匯入。\n'))
                archive.writestr('README.txt', '此壓縮檔僅含已完成的標註，不包含圖片；未標註圖片不匯出。\n' + instructions)
                archive.writestr('manifest.json', json.dumps({
                    'name': dataset['name'], 'mode': dataset['mode'], 'classes': dataset['classes'],
                    'image_count': len(images), 'includes_images': False, 'images': entries,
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

        filename = quote(f'{dataset["name"]}-labels.zip', safe='')
        return StreamingResponse(chunks(), media_type='application/zip', headers={
            'Content-Disposition': f"attachment; filename=labels.zip; filename*=UTF-8''{filename}",
            'Cache-Control': 'no-store',
        })

    app.include_router(router)
