"""Local PatchCore: frozen WideResNet50-2, coreset and exact squared-L2 1-NN.

Feature aggregation follows amazon-science/patchcore-inspection (layer2/layer3,
3x3 unfolded patches, bilinear grid alignment, mean mapping to 1024 dimensions).
Only fit() builds a normal memory bank; prediction never learns from query images.
Runtime loading is local and explicit and never downloads or substitutes a model.
"""
from __future__ import annotations

import hashlib
import importlib.util
from itertools import islice
from contextlib import contextmanager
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
    available = configured and not missing
    if available:
        try:
            _cuda_device()
        except (ImportError, RuntimeError, OSError, ValueError) as exc:
            available = loaded = False
            message = str(exc)
    return {'configured': configured, 'loaded': loaded, 'message': message,
            'available': available, 'backbone': 'wide_resnet50_2'}


def _config(config: dict) -> dict:
    result = dict(config)
    size = result.get('size', 256)
    limit = result.get('max_vectors', MAX_VECTORS)
    seed = result.get('seed', 0)
    ratio = result.get('coreset_ratio', 0.1)
    batch = result.get('batch', 8)
    if isinstance(size, bool) or int(size) != size or not 32 <= int(size) <= 512 or int(size) % 32:
        raise ValueError('PatchCore size 必須為 32–512 間的 32 倍數。')
    if isinstance(limit, bool) or int(limit) != limit or not 1 <= int(limit) <= MAX_VECTORS:
        raise ValueError('PatchCore max_vectors 必須介於 1 與 50000。')
    if isinstance(seed, bool) or int(seed) != seed or not 0 <= int(seed) < 2 ** 32:
        raise ValueError('PatchCore seed 必須為 0–4294967295 的整數。')
    if isinstance(ratio, bool) or not math.isfinite(float(ratio)) or not 0 < float(ratio) <= 1:
        raise ValueError('PatchCore coreset_ratio 必須大於 0 且不超過 1。')
    if isinstance(batch, bool) or int(batch) != batch or not 1 <= int(batch) <= 256:
        raise ValueError('PatchCore batch 必須介於 1 與 256。')
    return {**result, 'size': int(size), 'max_vectors': int(limit),
            'seed': int(seed), 'coreset_ratio': float(ratio), 'batch': int(batch),
            'model_path': str(_model_path(result.get('model_path'))),
            'device': result.get('device', 'cuda:0')}


def _cuda_device(device=None) -> str:
    from .gpu_selection import inference_device
    resolved = inference_device(device)
    if not str(resolved).startswith('cuda:'):
        raise NotReady('PatchCore 必須使用 CUDA GPU；不會改用 CPU。')
    return resolved


@contextmanager
def _cuda_memory_guard(stage: str):
    import torch
    try:
        yield
    except torch.cuda.OutOfMemoryError as exc:
        raise NotReady(f'PatchCore {stage} CUDA 顯存不足；請釋放 GPU 顯存或降低 '
                       'batch／影像尺寸後重試；不會改用 CPU。') from exc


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
        device = _cuda_device(device)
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

    def features_batch(self, images: list[np.ndarray], size: int):
        """Prepare compatible uint8 pixels, then normalize and extract on CUDA."""
        import torch
        if not images:
            raise ValueError('PatchCore 批次不可為空。')
        pixels = []
        for image in images:
            if image.ndim != 3 or image.shape[2] != 3 or not image.size:
                raise ValueError('PatchCore 輸入必須為非空 BGR 三通道影像。')
            if image.dtype != np.uint8:
                raise ValueError('PatchCore 輸入必須為 uint8 BGR 影像。')
            # Preserve existing bank recipes: OpenCV rounds resized uint8 pixels.
            pixels.append(cv2.cvtColor(cv2.resize(image, (size, size),
                                                  interpolation=cv2.INTER_LINEAR),
                                       cv2.COLOR_BGR2RGB))
        with _cuda_memory_guard(f'特徵擷取（batch={len(images)}）'), torch.inference_mode():
            tensor = torch.from_numpy(np.stack(pixels)).to(self.device)
            tensor = tensor.permute(0, 3, 1, 2).contiguous().float().div_(255.0)
            mean = tensor.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = tensor.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            tensor.sub_(mean).div_(std)
            model = self.model
            tensor = model.maxpool(model.relu(model.bn1(model.conv1(tensor))))
            tensor = model.layer1(tensor)
            layer2 = model.layer2(tensor)
            layer3 = model.layer3(layer2)
            vectors = aggregate_features(layer2, layer3)
        if not torch.isfinite(vectors).all().item():
            raise NotReady('PatchCore 骨幹輸出非有限數值，請檢查權重。')
        return vectors, (int(layer2.shape[-2]), int(layer2.shape[-1]))

    def features(self, image: np.ndarray, size: int):
        return self.features_batch([image], size)


def _get_extractor(config: dict):
    global _extractor
    path = _model_path(config.get('model_path'))
    signature = model_signature(str(path))
    if config.get('model_signature') and config['model_signature'] != signature:
        raise NotReady('PatchCore 權重內容已變更，必須重建記憶庫及校準。')
    device = config.get('device', 'cuda:0')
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


def nearest_squared_l2(query, bank: np.ndarray, *,
                       query_chunk: int = 256, bank_chunk: int = CHUNK_SIZE,
                       cancelled: Cancellation | None = None,
                       device=None) -> tuple[np.ndarray, np.ndarray]:
    """CUDA exhaustive 1-NN with bounded distance storage and float64 products.

    Float64 avoids cancellation for close embeddings; ties retain the first index.
    Host arrays and memory maps are only transferred/serialized, never searched.
    """
    import torch
    device = _cuda_device(device)
    if query.ndim != 2 or bank.ndim != 2 or query.shape[1] != bank.shape[1] or not len(bank):
        raise ValueError('最近鄰輸入必須為相同維度的矩陣，且記憶庫不可為空。')
    if query_chunk < 1 or bank_chunk < 1:
        raise ValueError('搜尋分塊大小必須大於 0。')
    scores = np.empty(len(query), dtype=np.float32)
    indices = np.empty(len(query), dtype=np.int64)
    with _cuda_memory_guard('最近鄰搜尋'), torch.inference_mode():
        # The persisted bank is capped at 50k x 1024 (~391 MiB in float64).
        # Keep it resident when affordable; otherwise stream bounded bank chunks.
        free, _ = torch.cuda.mem_get_info(device)
        resident = None
        if bank.nbytes * (8 / bank.dtype.itemsize) < free * 0.3:
            resident = torch.tensor(np.asarray(bank), device=device, dtype=torch.float64)
            if not torch.isfinite(resident).all().item():
                raise ValueError('記憶庫特徵不可含 NaN 或 Infinity。')
        for start in range(0, len(query), query_chunk):
            _check_cancelled(cancelled)
            source = query[start:start + query_chunk]
            queries = (source.to(device=device, dtype=torch.float64)
                       if isinstance(source, torch.Tensor) else
                       torch.tensor(np.asarray(source), device=device, dtype=torch.float64))
            if not torch.isfinite(queries).all().item():
                raise ValueError('最近鄰特徵不可含 NaN 或 Infinity。')
            minima = torch.full((len(queries),), float('inf'), device=device, dtype=torch.float64)
            matches = torch.zeros(len(queries), device=device, dtype=torch.int64)
            query_norm = (queries * queries).sum(dim=1, keepdim=True)
            for offset in range(0, len(bank), bank_chunk):
                _check_cancelled(cancelled)
                reference = (resident[offset:offset + bank_chunk] if resident is not None else
                             torch.tensor(np.asarray(bank[offset:offset + bank_chunk]),
                                          device=device, dtype=torch.float64))
                if resident is None and not torch.isfinite(reference).all().item():
                    raise ValueError('記憶庫特徵不可含 NaN 或 Infinity。')
                distances = query_norm + (reference * reference).sum(dim=1).unsqueeze(0)
                distances.addmm_(queries, reference.T, beta=1, alpha=-2).clamp_min_(0)
                values, winners = distances.min(dim=1)
                replace = values < minima
                minima = torch.where(replace, values, minima)
                matches = torch.where(replace, winners + offset, matches)
            scores[start:start + len(queries)] = minima.float().cpu().numpy()
            indices[start:start + len(queries)] = matches.cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError('PatchCore 距離超出有限 float32 範圍。')
    return scores, indices


def approximate_greedy_coreset(features: np.ndarray, count: int, *, seed: int = 0,
                                directory: Path | None = None,
                                progress: Progress | None = None,
                                cancelled: Cancellation | None = None,
                                device=None) -> np.ndarray:
    """CUDA projection, 10-anchor initialization and exact farthest-first updates.

    Original vectors stay disk-backed. The small projected matrix and distances
    remain on CUDA throughout selection. NumPy's seeded RNG preserves the existing
    projection/anchor recipe; it does not perform feature or distance calculations.
    """
    import torch
    device = _cuda_device(device)
    if features.ndim != 2 or not 1 <= count <= len(features):
        raise ValueError('Coreset 數量必須介於 1 與原始特徵數量。')
    _check_cancelled(cancelled)
    if count == len(features):
        _notify(progress, 'coreset', count, count, '保留全部正常特徵')
        selected = torch.arange(count, device=device, dtype=torch.int64).cpu().numpy()
        _check_cancelled(cancelled)
        return selected
    dimensions = min(128, features.shape[1])
    free, _ = torch.cuda.mem_get_info(device)
    # Resident projection, norms/minima and bounded double-precision workspace.
    needed = (len(features) * (dimensions * 8 + 32)
              + CHUNK_SIZE * (features.shape[1] * 8 + dimensions * 16))
    if needed > free * 0.8:
        raise NotReady('Coreset 所需 CUDA 顯存不足；請釋放 GPU 顯存或減少訓練資料／尺寸後重試。')
    rng = np.random.default_rng(seed)
    scale = 1 / math.sqrt(features.shape[1])
    # Double accumulation then float32 storage preserves the original projected
    # vector precision without depending on global TF32/matmul settings.
    with _cuda_memory_guard('代表性特徵選取'), torch.inference_mode():
        mapper = None if dimensions == features.shape[1] else torch.tensor(
            rng.uniform(-scale, scale, (features.shape[1], dimensions)).astype(np.float32),
            device=device, dtype=torch.float64)
        projected = torch.empty((len(features), dimensions), device=device, dtype=torch.float64)
        _notify(progress, 'projection', 0, len(features), '在 GPU 投影正常特徵以進行代表性抽樣')
        for start in range(0, len(features), CHUNK_SIZE):
            _check_cancelled(cancelled)
            block = torch.tensor(np.asarray(features[start:start + CHUNK_SIZE]),
                                 device=device, dtype=torch.float64)
            if not torch.isfinite(block).all().item():
                raise ValueError('Coreset 特徵不可含 NaN 或 Infinity。')
            projected[start:start + len(block)] = (block if mapper is None else
                                                   (block @ mapper).float().double())
            _notify(progress, 'projection', start + len(block), len(features), '在 GPU 投影正常特徵')
        anchor_ids = torch.tensor(rng.choice(len(features), min(10, len(features)), replace=False),
                                  device=device, dtype=torch.int64)
        anchors = projected[anchor_ids]
        norms = torch.empty(len(features), device=device, dtype=torch.float64)
        minima = torch.empty(len(features), device=device, dtype=torch.float64)
        _notify(progress, 'coreset_init', 0, len(features), '在 GPU 初始化抽樣距離')
        for start in range(0, len(features), CHUNK_SIZE):
            _check_cancelled(cancelled)
            block = projected[start:start + CHUNK_SIZE]
            norms[start:start + len(block)] = (block * block).sum(dim=1)
            distances = norms[start:start + len(block)].unsqueeze(1) + (anchors * anchors).sum(1)
            distances.addmm_(block, anchors.T, beta=1, alpha=-2).clamp_min_(0).sqrt_()
            minima[start:start + len(block)] = distances.mean(dim=1).square()
            _notify(progress, 'coreset_init', start + len(block), len(features), '在 GPU 初始化抽樣距離')
        selected = torch.empty(count, device=device, dtype=torch.int64)
        poll_interval = min(64, max(1, count // 100))
        stream = torch.cuda.current_stream(device)
        # Squared distances have the same farthest-first ordering. No N x N matrix,
        # per-vector host loop or per-iteration device-to-host transfer is needed.
        for iteration in range(count):
            if iteration % poll_interval == 0:
                # The cancellation callback reads persistent job state. Poll at
                # bounded GPU-work intervals instead of issuing one DB read per
                # selected vector, and drain queued work before checking it.
                stream.synchronize()
                _check_cancelled(cancelled)
            winner = torch.argmax(minima)
            selected[iteration] = winner
            anchor = projected.index_select(0, winner.reshape(1)).squeeze(0)
            distances = torch.mv(projected, anchor).mul_(-2).add_(norms).add_((anchor * anchor).sum())
            distances.clamp_min_(0)
            torch.minimum(minima, distances, out=minima)
            minima.scatter_(0, winner.reshape(1), -float('inf'))
            if iteration % max(1, count // 100) == 0 or iteration + 1 == count:
                # Bound the queued GPU work so cancellation and progress are real.
                stream.synchronize()
                _notify(progress, 'coreset', iteration + 1, count, '在 GPU 選取代表性正常特徵')
        result = selected.cpu().numpy()
        _check_cancelled(cancelled)
        return result


def _close_memmap(array) -> None:
    if isinstance(array, np.memmap):
        array._mmap.close()


def fit(images: Iterable[np.ndarray], directory: Path, config: dict,
        progress: Progress | None = None,
        cancelled: Cancellation | None = None) -> dict:
    """Build a new immutable bank from already aligned/cropped uint8 BGR images."""
    import torch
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
            source = iter(images)
            while batch_images := list(islice(source, config['batch'])):
                _check_cancelled(cancelled)
                try:
                    device_vectors, current_grid = extractor.features_batch(batch_images, config['size'])
                    vectors = device_vectors.cpu().numpy()
                    del device_vectors
                except torch.cuda.OutOfMemoryError as exc:
                    raise NotReady(f'PatchCore CUDA 顯存不足（batch={len(batch_images)}）；'
                                   '請降低 batch 或影像尺寸後重試；不會改用 CPU。') from exc
                if (vectors.ndim != 2 or vectors.shape[1] != EMBEDDING_DIM
                        or len(vectors) != len(batch_images) * current_grid[0] * current_grid[1]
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
                image_count += len(batch_images)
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
                                                 cancelled=cancelled, device=extractor.device)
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
                                                    'max_vectors', 'seed', 'device', 'batch')}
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
              original_shape: tuple[int, int], *, device=None) -> np.ndarray:
    """CUDA bilinear upsample and sigma=4 Gaussian with symmetric edge pixels."""
    import torch
    import torch.nn.functional as functional
    device = _cuda_device(device)
    with _cuda_memory_guard('異常熱圖'), torch.inference_mode():
        matrix = torch.tensor(np.asarray(patch_scores), device=device, dtype=torch.float32).reshape(1, 1, *grid)
        matrix = functional.interpolate(matrix, (size, size), mode='bilinear', align_corners=False)
        coordinates = torch.arange(-16, 17, device=device, dtype=torch.float32)
        kernel = torch.exp(-coordinates.square() / 32)
        kernel.div_(kernel.sum())
        # torch's reflect padding excludes the edge pixel; OpenCV BORDER_REFLECT
        # includes it. Explicit mirrored indices preserve the saved map recipe.
        indices = torch.arange(-16, size + 16, device=device).remainder(2 * size)
        indices = torch.where(indices < size, indices, 2 * size - 1 - indices)
        matrix = functional.conv2d(matrix.index_select(3, indices), kernel.view(1, 1, 1, 33))
        matrix = functional.conv2d(matrix.index_select(2, indices), kernel.view(1, 1, 33, 1))
        matrix = functional.interpolate(matrix, original_shape, mode='bilinear', align_corners=False)
        return matrix[0, 0].cpu().numpy()


def predict(image: np.ndarray, directory: Path, config: dict) -> tuple[np.ndarray, float]:
    import torch
    metadata = validate_bank(directory, config)
    extractor = _get_extractor({**metadata, **config})
    vectors, grid = extractor.features(image, metadata['size'])
    if list(grid) != metadata['grid']:
        raise NotReady('待測特徵網格與記憶庫不符。')
    bank = np.load(Path(directory) / 'memory_bank.npy', allow_pickle=False, mmap_mode='r')
    try:
        distances, _ = nearest_squared_l2(vectors, bank, device=extractor.device)
    finally:
        _close_memmap(bank)
    # This raw maximum decides image quality; smoothing cannot turn NG into OK.
    image_score = torch.tensor(distances, device=extractor.device).max().item()
    return score_map(distances, grid, metadata['size'], image.shape[:2], device=extractor.device), image_score
