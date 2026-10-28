"""Optional local Ultralytics inference using immutable version checkpoints."""

import hashlib
import os
from pathlib import Path
import threading
import weakref

from .training_data import resize_roi
from . import gpu_selection

MODELS = {}
MODEL_LOCK = threading.RLock()
# Modules whose every parameter/buffer was verified on a device (module -> torch.device).
_VERIFIED = weakref.WeakKeyDictionary()


def _model_path(kind, model_path=None):
    if kind not in ('classifier', 'detector'):
        raise ValueError('模型工作類型不符')
    key = 'DETECTOR_MODEL_PATH' if kind == 'detector' else 'CLASSIFIER_MODEL_PATH'
    value = str(model_path) if model_path is not None else os.getenv(key, '')
    return key, value, Path(value)


def model_signature(kind, model_path=None):
    _, value, path = _model_path(kind, model_path)
    digest = hashlib.sha256()
    digest.update(value.encode())
    if value and path.is_file():
        with path.open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
    return digest.hexdigest()


def load_model(kind, model_path=None, device=None):
    from .vision import NotReady
    key, value, path = _model_path(kind, model_path)
    if not value or not path.is_file():
        raise NotReady(f'尚未設定 {key}。請提供已訓練、可信任的本機模型檔案；不會自動下載通用模型')
    device = gpu_selection.inference_device(device)
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise NotReady('請安裝 requirements-supervised.txt 啟用分類／偵測訓練與推論') from exc
    signature = model_signature(kind, model_path)
    cache_key = (kind, str(path.resolve()), str(device))
    with MODEL_LOCK:
        if cache_key not in MODELS or MODELS[cache_key][0] != signature:
            try:
                model = None
                if kind == 'classifier':
                    from .efficientnet import load_adapter
                    model = load_adapter(value, device)
                if model is None:
                    model = YOLO(value).to(device)
            except Exception as exc:
                raise NotReady(f'無法載入本機模型：{exc}') from exc
            if model.task != ('detect' if kind == 'detector' else 'classify'):
                raise NotReady('模型工作類型不符，請使用對應的偵測或分類模型')
            MODELS[cache_key] = (signature, model)
        return MODELS[cache_key][1]


def status(kind, model_path=None, device=None):
    key, value, path = _model_path(kind, model_path)
    device_error = None
    try:
        device = gpu_selection.inference_device(device)
    except ValueError as exc:
        device_error = str(exc)
    cache_key = (kind, str(path.resolve()), str(device))
    loaded = not device_error and cache_key in MODELS and MODELS[cache_key][0] == model_signature(kind, model_path)
    model = MODELS[cache_key][1] if loaded else None
    names = getattr(model, 'names', {})
    classes = [str(names[k]) for k in sorted(names)] if isinstance(names, dict) else list(names)
    configured = bool(value) and path.is_file()
    return {
        'configured': configured, 'loaded': loaded, 'classes': classes,
        'model': path.name if configured else '',
        'demo': path.name in ('yolo11n.pt', 'yolo11n-cls.pt', 'yolo26n.pt', 'yolo26m.pt', 'efficientnet_v2_m-dc08266a.pth'),
        'message': device_error or ('已驗證可載入' if loaded else ('已設定；請驗證模型' if configured else f'尚未設定 {key}')),
    }


def _require_model_device(model, device):
    """Validate cached models without moving shared objects between devices."""
    import torch
    from .vision import NotReady

    expected = torch.device(device)

    def check_module(module):
        if not isinstance(module, torch.nn.Module):
            raise NotReady(f'快取模型未位於指定 GPU {device}，請重新載入模型')
        # Scan every tensor once per module and device; later frames re-check one
        # parameter (a device move relocates all of them), keeping per-frame cost low.
        if _VERIFIED.get(module) == expected:
            first = next(module.parameters(), None)
            if first is None or first.device == expected:
                return
        if any(tensor.device != expected
               for tensors in (module.parameters(), module.buffers())
               for tensor in tensors):
            raise NotReady(f'快取模型未位於指定 GPU {device}，請重新載入模型')
        _VERIFIED[module] = expected

    declared = getattr(model, 'device', None)
    if declared is not None and torch.device(declared) != expected:
        raise NotReady(f'快取模型的執行裝置與指定 GPU {device} 不符，請重新載入模型')
    check_module(getattr(model, 'model', None))
    predictor = getattr(model, 'predictor', None)
    if predictor is not None:
        if getattr(predictor, 'device', None) is None or torch.device(predictor.device) != expected:
            raise NotReady(f'快取推論器未位於指定 GPU {device}，請重新載入模型')
        backend = getattr(predictor, 'model', None)
        backend_device = getattr(backend, 'device', None)
        if backend_device is not None and torch.device(backend_device) != expected:
            raise NotReady(f'快取推論後端未位於指定 GPU {device}，請重新載入模型')
        # AutoBackend delegates to a PyTorch model in current Ultralytics;
        # older releases registered that same model as a child module.
        check_module(getattr(backend, 'model', backend))


def predict(kind, image, size, model_path=None, device=None, iou=.7, *, loaded_model=None):
    from .vision import NotReady
    default_device = device is None
    device = gpu_selection.inference_device(device)
    # Preserve the legacy adapter entry point for old read-only result workflows.
    if loaded_model is None:
        model = load_model(kind) if model_path is None and default_device else load_model(kind, model_path, device)
    else:
        # The session validated the immutable checkpoint at startup. Reuse that
        # exact object without reading the full weights again for every crop.
        expected_task = {'detector': 'detect', 'classifier': 'classify'}.get(kind)
        if expected_task is None or getattr(loaded_model, 'task', None) != expected_task:
            raise NotReady('模型工作類型不符，請使用對應的偵測或分類模型')
        model = loaded_model
    if kind == 'classifier' and hasattr(model, 'classify'):
        with MODEL_LOCK:
            _require_model_device(model, device)
            return model.classify(image, size)
    height, width = image.shape[:2]
    prepared = resize_roi(image, size)
    options = {'iou': iou} if kind == 'detector' else {}
    with MODEL_LOCK:  # Ultralytics reuses mutable predictor state.
        _require_model_device(model, device)
        source = prepared
        if kind == 'detector' or model_path is not None:
            # Tensor input preserves the full resized ROI and moves floating-point
            # preprocessing onto CUDA. For versioned classifiers it also bypasses
            # Ultralytics' RandomResizedCrop/CenterCrop, matching dataset export.
            import torch
            source = torch.from_numpy(prepared.transpose(2, 0, 1).copy()).to(device)
            source = source.flip(0).float().div_(255).unsqueeze(0)
        result = model.predict(source=source, imgsz=size, conf=.001, verbose=False, save=False, device=device, **options)[0]
    if kind == 'classifier':
        if result.probs is None:
            raise NotReady('分類模型未回傳類別機率')
        if result.probs.data.device.type != 'cuda':
            raise NotReady('分類推論未在 CUDA GPU 執行')
        probs = result.probs.data.cpu().numpy()
        return {'classes': [{'name': str(result.names[i]), 'confidence': float(p)} for i, p in enumerate(probs)]}
    if result.boxes is None:
        raise NotReady('偵測模型未回傳方框資料')
    if result.boxes.data.device.type != 'cuda':
        raise NotReady('偵測推論未在 CUDA GPU 執行')
    import torch
    boxes = result.boxes
    # One device-to-host copy for all boxes instead of several per box.
    rows = torch.cat([boxes.xyxy, boxes.conf[:, None], boxes.cls[:, None]], 1).cpu().tolist()
    return {'detections': [{
        'bbox': [x1 * width / size, y1 * height / size, x2 * width / size, y2 * height / size],
        'name': str(result.names[int(cls)]), 'confidence': float(conf),
    } for x1, y1, x2, y2, conf, cls in rows]}
