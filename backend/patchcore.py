"""Local PatchCore: frozen WideResNet50-2, coreset and exact squared-L2 1-NN.

Feature aggregation follows amazon-science/patchcore-inspection (layer2/layer3,
3x3 unfolded patches, bilinear grid alignment, mean mapping to 1024 dimensions).
Only fit() builds a normal memory bank; prediction never learns from query images.
Runtime loading is local and explicit and never downloads or substitutes a model.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Callable, Iterable

import cv2
import numpy as np


ALGORITHM = 'patchcore_wrn50_2_layer2_layer3_v1'
SCORE_METHOD = 'max_1nn_l2_squared_v1'
EMBEDDING_DIM = 1024
MAX_VECTORS = 50_000
DEFAULT_TEMP_BYTES = 4 * 1024 ** 3
CHUNK_SIZE = 4096
Progress = Callable[[dict], None]
Cancellation = Callable[[], bool]
_extractor = None
_model_lock = threading.RLock()


class NotReady(RuntimeError):
    """The trusted model or completed memory bank is unavailable."""


class Cancelled(RuntimeError):
    """Cooperative cancellation; no completed manifest has been published."""


def _check_cancelled(cancelled: Cancellation | None) -> None:
    if cancelled and cancelled():
        raise Cancelled('PatchCore 工作已取消。')


def _notify(progress: Progress | None, stage: str, count: int,
            total: int, message: str) -> None:
    if progress:
        progress({'stage': stage, 'progress': count, 'total': total,
                  'message': message})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _model_path(path: str | None = None) -> Path:
    location = path or os.getenv('PATCHCORE_MODEL_PATH', '')
    if not location or not Path(location).is_file():
        raise NotReady('PatchCore 尚未就緒：請安裝本機 WideResNet50-2 ImageNet '
                       '權重並設定 PATCHCORE_MODEL_PATH。')
    return Path(location).resolve()


def model_signature(path: str | None = None) -> str:
    """Full weight-file SHA-256, including same-size/same-mtime replacements."""
    return _sha256(_model_path(path))


def status() -> dict:
    location = os.getenv('PATCHCORE_MODEL_PATH', '')
    configured = bool(location and Path(location).is_file())
    missing = [name for name in ('torch', 'torchvision')
               if importlib.util.find_spec(name) is None]
    loaded = bool(configured and _extractor is not None
                  and str(_extractor.path) == str(Path(location).resolve())
                  and _extractor.signature == model_signature(location))
    if not configured:
        message = '請安裝本機 WideResNet50-2 ImageNet 權重並設定 PATCHCORE_MODEL_PATH。'
    elif missing:
        message = '請安裝 requirements-model.txt；缺少：' + ', '.join(missing)
    else:
        message = 'WideResNet50-2 已載入。' if loaded else '已設定本機權重；建立記憶庫時檢查並載入。'
    return {'configured': configured, 'loaded': loaded, 'message': message,
            'available': configured and not missing, 'backbone': 'wide_resnet50_2'}


def _config(config: dict) -> dict:
    result = dict(config)
    size = result.get('size', 256)
    limit = result.get('max_vectors', MAX_VECTORS)
    seed = result.get('seed', 0)
    ratio = result.get('coreset_ratio', 0.1)
    if isinstance(size, bool) or int(size) != size or not 32 <= int(size) <= 512 or int(size) % 32:
        raise ValueError('PatchCore size 必須為 32–512 間的 32 倍數。')
    if isinstance(limit, bool) or int(limit) != limit or not 1 <= int(limit) <= MAX_VECTORS:
        raise ValueError('PatchCore max_vectors 必須介於 1 與 50000。')
    if isinstance(seed, bool) or int(seed) != seed or not 0 <= int(seed) < 2 ** 32:
        raise ValueError('PatchCore seed 必須為 0–4294967295 的整數。')
    if isinstance(ratio, bool) or not math.isfinite(float(ratio)) or not 0 < float(ratio) <= 1:
        raise ValueError('PatchCore coreset_ratio 必須大於 0 且不超過 1。')
    return {**result, 'size': int(size), 'max_vectors': int(limit),
            'seed': int(seed), 'coreset_ratio': float(ratio),
            'model_path': str(_model_path(result.get('model_path'))),
            'device': result.get('device', 'auto')}


def aggregate_features(layer2, layer3):
    """Aggregate two BCHW tensors exactly in the reference patch order."""
    import torch
    import torch.nn.functional as functional

    batch, _, height, width = layer2.shape
    mapped = []
    for feature in (layer2, layer3):
        _, channels, rows, columns = feature.shape
        patches = functional.unfold(feature, kernel_size=3, padding=1, stride=1)
        # B x (C*3*3) x H x W; interpolate each channel/patch offset.
        patches = patches.reshape(batch, channels * 9, rows, columns)
        if (rows, columns) != (height, width):
            patches = functional.interpolate(patches, (height, width),
                                             mode='bilinear', align_corners=False)
        patches = patches.permute(0, 2, 3, 1).reshape(batch * height * width, 1, -1)
        mapped.append(functional.adaptive_avg_pool1d(patches, EMBEDDING_DIM).squeeze(1))
    joined = torch.stack(mapped, dim=1).reshape(batch * height * width, 1, -1)
    return functional.adaptive_avg_pool1d(joined, EMBEDDING_DIM).squeeze(1)


class _WideResNetExtractor:
    def __init__(self, path: Path, signature: str, device: str):
        try:
            import torch
            from torchvision.models import wide_resnet50_2
        except (ImportError, RuntimeError, OSError) as exc:
            raise NotReady('PatchCore 模型依賴無法載入，請安裝相容的 torch/torchvision。') from exc
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else (
                'mps' if torch.backends.mps.is_available() else 'cpu')
        if str(device).isdigit():
            device = f'cuda:{device}'
        if device not in ('cpu', 'cuda', 'mps') and not str(device).startswith('cuda:'):
            raise ValueError('PatchCore device 僅支援 auto、cpu、mps、cuda 或 cuda:N。')
        if str(device).startswith('cuda') and not torch.cuda.is_available():
            raise NotReady('已指定 CUDA，但目前無可用 CUDA 裝置。')
        if device == 'mps' and not torch.backends.mps.is_available():
            raise NotReady('已指定 MPS，但目前無可用 MPS 裝置。')
        try:
            # weights=None is intentional: no internet access in inference.
            model = wide_resnet50_2(weights=None)
            state = torch.load(path, map_location='cpu', weights_only=True)
            if isinstance(state, dict) and 'state_dict' in state:
                state = state['state_dict']
            model.load_state_dict(state, strict=True)
            model.requires_grad_(False).eval().to(device)
        except Exception as exc:
            raise NotReady('本機權重不是可載入的 WideResNet50-2 state_dict，或裝置記憶體不足。') from exc
        self.model, self.device = model, device
        self.path, self.signature = path, signature

    def features(self, image: np.ndarray, size: int) -> tuple[np.ndarray, tuple[int, int]]:
        import torch
        if image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError('PatchCore 輸入必須為非空 BGR 三通道影像。')
        if image.dtype != np.uint8:
            raise ValueError('PatchCore 輸入必須為 uint8 BGR 影像。')
        rgb = cv2.cvtColor(cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR),
                           cv2.COLOR_BGR2RGB)
        values = rgb.astype(np.float32) / 255.0
        values = (values - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
            [0.229, 0.224, 0.225], np.float32)
        tensor = torch.from_numpy(values.transpose(2, 0, 1).copy()).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            model = self.model
            tensor = model.maxpool(model.relu(model.bn1(model.conv1(tensor))))
            tensor = model.layer1(tensor)
            layer2 = model.layer2(tensor)
            layer3 = model.layer3(layer2)
            vectors = aggregate_features(layer2, layer3).cpu().numpy().astype(np.float32)
        if not np.isfinite(vectors).all():
            raise NotReady('PatchCore 骨幹輸出非有限數值，請檢查權重。')
        return vectors, (int(layer2.shape[-2]), int(layer2.shape[-1]))


def _get_extractor(config: dict):
    global _extractor
    path = _model_path(config.get('model_path'))
    signature = model_signature(str(path))
    if config.get('model_signature') and config['model_signature'] != signature:
        raise NotReady('PatchCore 權重內容已變更，必須重建記憶庫及校準。')
    device = config.get('device', 'auto')
    with _model_lock:
        if (_extractor is None or _extractor.path != path
                or _extractor.signature != signature
                or getattr(_extractor, 'requested_device', None) != device):
            _extractor = _WideResNetExtractor(path, signature, device)
            _extractor.requested_device = device
        return _extractor


def verify_model(config: dict | None = None) -> dict:
    """Actually load and validate a trusted local WideResNet50-2 checkpoint."""
    normalized = _config(config or {})
    extractor = _get_extractor(normalized)
    return {'configured': True, 'loaded': True, 'available': True,
            'message': 'WideResNet50-2 權重已通過架構檢查並載入。',
            'backbone': 'wide_resnet50_2', 'model': extractor.path.name,
            'model_signature': extractor.signature, 'device': extractor.device}


def nearest_squared_l2(query: np.ndarray, bank: np.ndarray, *,
                       query_chunk: int = 256, bank_chunk: int = CHUNK_SIZE,
                       cancelled: Cancellation | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Exact exhaustive 1-NN with O(query_chunk * bank_chunk) distance storage.

    Float64 dot products avoid severe cancellation for close float32 embeddings.
    Ties select the earliest bank index, independent of chunk boundaries.
    """
    if query.ndim != 2 or bank.ndim != 2 or query.shape[1] != bank.shape[1] or not len(bank):
        raise ValueError('最近鄰輸入必須為相同維度的矩陣，且記憶庫不可為空。')
    if query_chunk < 1 or bank_chunk < 1:
        raise ValueError('搜尋分塊大小必須大於 0。')
    scores = np.empty(len(query), dtype=np.float32)
    indices = np.empty(len(query), dtype=np.int64)
    for start in range(0, len(query), query_chunk):
        _check_cancelled(cancelled)
        queries = np.asarray(query[start:start + query_chunk], dtype=np.float64)
        if not np.isfinite(queries).all():
            raise ValueError('最近鄰特徵不可含 NaN 或 Infinity。')
        minima = np.full(len(queries), np.inf)
        matches = np.zeros(len(queries), dtype=np.int64)
        query_norm = np.einsum('ij,ij->i', queries, queries)[:, None]
        for offset in range(0, len(bank), bank_chunk):
            _check_cancelled(cancelled)
            reference = np.asarray(bank[offset:offset + bank_chunk], dtype=np.float64)
            if not np.isfinite(reference).all():
                raise ValueError('記憶庫特徵不可含 NaN 或 Infinity。')
            distances = query_norm + np.einsum('ij,ij->i', reference, reference)[None, :]
            distances -= 2 * (queries @ reference.T)
            np.maximum(distances, 0, out=distances)
            winners = np.argmin(distances, axis=1)
            values = distances[np.arange(len(queries)), winners]
            replace = values < minima
            minima[replace] = values[replace]
            matches[replace] = offset + winners[replace]
        scores[start:start + len(queries)] = minima
        indices[start:start + len(queries)] = matches
    if not np.isfinite(scores).all():
        raise ValueError('PatchCore 距離超出有限 float32 範圍。')
    return scores, indices


def approximate_greedy_coreset(features: np.ndarray, count: int, *, seed: int = 0,
                                directory: Path | None = None,
                                progress: Progress | None = None,
                                cancelled: Cancellation | None = None) -> np.ndarray:
    """Seeded random projection, 10-anchor initialization and farthest-first selection.

    Returns indices into the ORIGINAL vectors. Projected vectors only guide subset
    selection and are never used for anomaly scoring. Disk-backed projection and
    chunked updates keep memory independent of the original feature matrix size.
    """
    if features.ndim != 2 or not 1 <= count <= len(features):
        raise ValueError('Coreset 數量必須介於 1 與原始特徵數量。')
    if count == len(features):
        _check_cancelled(cancelled)
        _notify(progress, 'coreset', count, count, '保留全部正常特徵')
        return np.arange(count, dtype=np.int64)
    with tempfile.TemporaryDirectory(prefix='projection-', dir=directory) as temporary:
        projected_path = Path(temporary) / 'projected.npy'
        dimensions = min(128, features.shape[1])
        projected = np.lib.format.open_memmap(projected_path, mode='w+', dtype=np.float32,
                                              shape=(len(features), dimensions))
        try:
            rng = np.random.default_rng(seed)
            scale = 1 / math.sqrt(features.shape[1])
            mapper = None if dimensions == features.shape[1] else rng.uniform(
                -scale, scale, (features.shape[1], dimensions)).astype(np.float32)
            _notify(progress, 'projection', 0, len(features), '投影正常特徵以進行代表性抽樣')
            for start in range(0, len(features), CHUNK_SIZE):
                _check_cancelled(cancelled)
                block = np.asarray(features[start:start + CHUNK_SIZE])
                projected[start:start + len(block)] = block if mapper is None else block @ mapper
                _notify(progress, 'projection', start+len(block), len(features), '投影正常特徵')
            projected.flush()
            anchors = np.asarray(projected[rng.choice(len(features), min(10, len(features)),
                                                     replace=False)], dtype=np.float64)
            minima = np.empty(len(features), dtype=np.float64)
            _notify(progress, 'coreset_init', 0, len(features), '初始化抽樣距離')
            for start in range(0, len(features), CHUNK_SIZE):
                _check_cancelled(cancelled)
                block = np.asarray(projected[start:start + CHUNK_SIZE], dtype=np.float64)
                # Only up to ten anchors, never an N x N distance matrix.
                distances = np.zeros((len(block), len(anchors)), dtype=np.float64)
                for index, anchor in enumerate(anchors):
                    delta = block - anchor
                    distances[:, index] = np.sqrt(np.einsum('ij,ij->i', delta, delta))
                minima[start:start + len(block)] = distances.mean(axis=1)
                _notify(progress, 'coreset_init', start+len(block), len(features), '初始化抽樣距離')
            selected = np.empty(count, dtype=np.int64)
            for iteration in range(count):
                _check_cancelled(cancelled)
                winner = int(np.argmax(minima))
                selected[iteration] = winner
                anchor = np.asarray(projected[winner], dtype=np.float64)
                for start in range(0, len(features), CHUNK_SIZE):
                    _check_cancelled(cancelled)
                    block = np.asarray(projected[start:start + CHUNK_SIZE], dtype=np.float64)
                    delta = block - anchor
                    distances = np.sqrt(np.einsum('ij,ij->i', delta, delta))
                    np.minimum(minima[start:start + len(block)], distances,
                               out=minima[start:start + len(block)])
                # Exclude selected indices even when all input vectors are equal.
                minima[winner] = -np.inf
                if iteration % max(1, count // 100) == 0 or iteration + 1 == count:
                    _notify(progress, 'coreset', iteration + 1, count, '選取代表性正常特徵')
            return selected
        finally:
            projected._mmap.close()


def _close_memmap(array) -> None:
    if isinstance(array, np.memmap):
        array._mmap.close()


def fit(images: Iterable[np.ndarray], directory: Path, config: dict,
        progress: Progress | None = None,
        cancelled: Cancellation | None = None) -> dict:
    """Build a new immutable bank from already aligned/cropped uint8 BGR images."""
    config = _config(config)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / name).exists() for name in ('manifest.json', 'memory_bank.npy',
                                                 'coreset_indices.npy')):
        raise ValueError('記憶庫目錄已有產物；請使用新的版本目錄。')
    _check_cancelled(cancelled)
    _notify(progress, 'load_model', 0, 0, '載入 WideResNet50-2 權重')
    extractor = _get_extractor(config)
    image_total = len(images) if hasattr(images, '__len__') else 0
    _notify(progress, 'features', 0, image_total, '準備擷取正常樣本特徵')
    max_temp_bytes = int(config.get('max_temp_bytes', DEFAULT_TEMP_BYTES))
    if max_temp_bytes < 1:
        raise ValueError('PatchCore 暫存空間預算必須大於 0。')
    with tempfile.TemporaryDirectory(prefix='.fit-', dir=directory) as temporary:
        staging = Path(temporary)
        raw_path = staging / 'embeddings.bin'
        image_count, vector_count, grid = 0, 0, None
        with raw_path.open('wb') as raw:
            for image in images:
                _check_cancelled(cancelled)
                vectors, current_grid = extractor.features(image, config['size'])
                if (vectors.ndim != 2 or vectors.shape[1] != EMBEDDING_DIM
                        or len(vectors) != current_grid[0] * current_grid[1]
                        or not np.isfinite(vectors).all()):
                    raise ValueError('PatchCore 特徵維度或數值不正確。')
                if grid is not None and current_grid != grid:
                    raise ValueError('所有建庫影像必須使用相同特徵網格。')
                grid = current_grid
                vector_count += len(vectors)
                count = max(1, int(vector_count * config['coreset_ratio']))
                if count > config['max_vectors']:
                    raise ValueError(f'Coreset 預計 {count} 個向量，超過 '
                                     f'{config["max_vectors"]} 上限；請減少資料、尺寸或調整抽樣比例後重試。')
                # Raw + projected + final bank + provenance; do not silently thin data.
                estimated_bytes = vector_count * (EMBEDDING_DIM + 128) * 4 + count * (EMBEDDING_DIM * 4 + 8)
                if estimated_bytes > max_temp_bytes:
                    raise ValueError('建庫暫存需求超過空間預算；請調整資料或抽樣設定。')
                needed = vectors.nbytes + vector_count * 128 * 4 + count * (EMBEDDING_DIM * 4 + 8)
                if shutil.disk_usage(staging).free < needed + 16 * 1024 ** 2:
                    raise ValueError('建庫磁碟空間不足。')
                np.asarray(vectors, dtype=np.float32).tofile(raw)
                image_count += 1
                _notify(progress, 'features', image_count, image_total, '擷取正常樣本特徵')
        if image_count == 0:
            raise ValueError('請先選取正常訓練圖片，再建立記憶庫。')
        raw_vectors = np.memmap(raw_path, mode='r', dtype=np.float32,
                                shape=(vector_count, EMBEDDING_DIM))
        bank = None
        try:
            count = max(1, int(vector_count * config['coreset_ratio']))
            selected = approximate_greedy_coreset(raw_vectors, count, seed=config['seed'],
                                                 directory=staging, progress=progress,
                                                 cancelled=cancelled)
            bank_path = staging / 'memory_bank.npy'
            _notify(progress, 'save_bank', 0, count, '保存 Memory Bank 與來源索引')
            bank = np.lib.format.open_memmap(bank_path, mode='w+', dtype=np.float32,
                                             shape=(count, EMBEDDING_DIM))
            for start in range(0, count, CHUNK_SIZE):
                _check_cancelled(cancelled)
                bank[start:start + CHUNK_SIZE] = raw_vectors[selected[start:start + CHUNK_SIZE]]
                _notify(progress, 'save_bank', min(start+CHUNK_SIZE,count), count, '保存 Memory Bank 向量')
            bank.flush()
            _close_memmap(bank)
            bank = None
            indices_path = staging / 'coreset_indices.npy'
            np.save(indices_path, selected, allow_pickle=False)
            _check_cancelled(cancelled)
            if model_signature(config['model_path']) != extractor.signature:
                raise NotReady('建庫期間模型權重內容變更；此次產物未保存。')
            metadata = {key: config[key] for key in ('size', 'model_path', 'coreset_ratio',
                                                    'max_vectors', 'seed', 'device')}
            metadata.update({
                'schema_version': 1, 'algorithm': ALGORITHM, 'score_method': SCORE_METHOD,
                'model_signature': extractor.signature, 'image_count': image_count,
                'vector_count': count, 'original_vector_count': vector_count,
                'embedding_dimension': EMBEDDING_DIM, 'grid': list(grid),
                'patches_per_image': grid[0] * grid[1], 'backbone': 'wide_resnet50_2',
                'layers': ['layer2', 'layer3'], 'patch_size': 3, 'patch_stride': 1,
                'pretrain_embedding_dimension': EMBEDDING_DIM, 'gaussian_sigma': 4,
                'preprocessing': 'full_roi_bilinear_rgb_imagenet_v1',
                'coreset_algorithm': 'approximate_greedy_128d_10anchors_v1',
                'bank_sha256': _sha256(bank_path), 'indices_sha256': _sha256(indices_path),
                'bytes': bank_path.stat().st_size,
            })
            (staging / 'manifest.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
            # Manifest is the commit marker. Failed/cancelled fits cannot be loaded.
            bank_path.replace(directory / 'memory_bank.npy')
            indices_path.replace(directory / 'coreset_indices.npy')
            (staging / 'manifest.json').replace(directory / 'manifest.json')
            _notify(progress, 'completed', image_count, image_count, '記憶庫已建立，請進行校準')
            return metadata
        finally:
            _close_memmap(bank)
            _close_memmap(raw_vectors)


def validate_bank(directory: Path, config: dict | None = None) -> dict:
    """Verify safe on-disk artifacts and immutable feature recipe before use."""
    directory, config = Path(directory), config or {}
    bank = indices = None
    try:
        metadata = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        if metadata.get('schema_version') != 1 or metadata.get('algorithm') != ALGORITHM:
            raise NotReady('記憶庫演算法版本不相容，請重新建庫。')
        if metadata.get('score_method') != SCORE_METHOD:
            raise NotReady('記憶庫評分方式不相容，請重新建庫與校準。')
        for key in ('size', 'coreset_ratio', 'max_vectors', 'seed', 'model_signature'):
            if key in config and config[key] != metadata.get(key):
                raise NotReady(f'記憶庫設定 {key} 已變更，請重新建庫與校準。')
        weight_path = config.get('model_path') or metadata.get('model_path')
        if model_signature(weight_path) != metadata.get('model_signature'):
            raise NotReady('記憶庫使用的模型權重已變更，請重新建庫與校準。')
        bank_path, indices_path = directory / 'memory_bank.npy', directory / 'coreset_indices.npy'
        if _sha256(bank_path) != metadata.get('bank_sha256') or _sha256(indices_path) != metadata.get('indices_sha256'):
            raise NotReady('記憶庫檔案校驗失敗；請重新建立此版本。')
        bank = np.load(bank_path, allow_pickle=False, mmap_mode='r')
        indices = np.load(indices_path, allow_pickle=False, mmap_mode='r')
        count = metadata.get('vector_count', 0)
        if (not 1 <= count <= MAX_VECTORS or bank.shape != (count, EMBEDDING_DIM)
                or bank.dtype != np.float32 or indices.shape != (count,) or indices.dtype != np.int64):
            raise NotReady('記憶庫形狀或資料格式不正確。')
        if (np.any(indices < 0) or np.any(indices >= metadata['original_vector_count'])
                or len(np.unique(indices)) != count):
            raise NotReady('記憶庫的來源索引不正確。')
        for start in range(0, count, CHUNK_SIZE):
            if not np.isfinite(bank[start:start + CHUNK_SIZE]).all():
                raise NotReady('記憶庫含非有限數值。')
        return metadata
    except NotReady:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise NotReady('記憶庫缺少完整且有效的 manifest 與向量檔案。') from exc
    finally:
        _close_memmap(bank)
        _close_memmap(indices)


def score_map(patch_scores: np.ndarray, grid: tuple[int, int], size: int,
              original_shape: tuple[int, int]) -> np.ndarray:
    """Bilinear upsample, sigma=4 at model scale, then restore original ROI."""
    matrix = np.asarray(patch_scores, dtype=np.float32).reshape(grid)
    matrix = cv2.resize(matrix, (size, size), interpolation=cv2.INTER_LINEAR)
    # scipy's default gaussian_filter sigma=4 uses radius=16 and reflect borders.
    matrix = cv2.GaussianBlur(matrix, (33, 33), sigmaX=4, sigmaY=4,
                              borderType=cv2.BORDER_REFLECT)
    height, width = original_shape
    return cv2.resize(matrix, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def predict(image: np.ndarray, directory: Path, config: dict) -> tuple[np.ndarray, float]:
    metadata = validate_bank(directory, config)
    extractor = _get_extractor({**metadata, **config})
    vectors, grid = extractor.features(image, metadata['size'])
    if list(grid) != metadata['grid']:
        raise NotReady('待測特徵網格與記憶庫不符。')
    bank = np.load(Path(directory) / 'memory_bank.npy', allow_pickle=False, mmap_mode='r')
    try:
        distances, _ = nearest_squared_l2(vectors, bank)
    finally:
        _close_memmap(bank)
    # This raw maximum decides image quality; smoothing cannot turn NG into OK.
    image_score = float(distances.max())
    return score_map(distances, grid, metadata['size'], image.shape[:2]), image_score
