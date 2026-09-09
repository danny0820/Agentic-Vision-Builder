"""Optional, local-only Ultralytics inference. No training and no weight downloads."""
from pathlib import Path
import os
import hashlib

MODELS={}


def model_signature(kind):
    value=os.getenv('DETECTOR_MODEL_PATH' if kind=='detector' else 'CLASSIFIER_MODEL_PATH','')
    p=Path(value)
    return hashlib.sha256(repr((value,p.stat().st_size,p.stat().st_mtime_ns) if value and p.is_file() else value).encode()).hexdigest()


def load_model(kind):
    from .vision import NotReady
    key='DETECTOR_MODEL_PATH' if kind=='detector' else 'CLASSIFIER_MODEL_PATH'
    path=os.getenv(key,'')
    if not path or not Path(path).is_file():raise NotReady(f'尚未設定 {key}。請提供已訓練、可信任的本機模型檔案；不會自動下載通用模型')
    try:from ultralytics import YOLO
    except ImportError as e:raise NotReady('請安裝 requirements-supervised.txt 啟用分類／偵測推論') from e
    signature=model_signature(kind)
    if kind not in MODELS or MODELS[kind][0]!=signature:
        model=YOLO(path)
        if model.task!=('detect' if kind=='detector' else 'classify'):raise NotReady('模型工作類型不符，請使用對應的偵測或分類模型')
        MODELS[kind]=(signature,model)
    return MODELS[kind][1]


def status(kind):
    key = 'DETECTOR_MODEL_PATH' if kind == 'detector' else 'CLASSIFIER_MODEL_PATH'
    path = Path(os.getenv(key, ''))
    loaded = kind in MODELS and MODELS[kind][0] == model_signature(kind)
    model = MODELS[kind][1] if loaded else None
    names = getattr(model, 'names', {})
    classes = list(names.values()) if isinstance(names, dict) else list(names)
    demo = path.name in ('yolo11n.pt', 'yolo11n-cls.pt')
    return {'configured': path.is_file(), 'loaded': loaded, 'classes': classes,
            'model': path.name if path.is_file() else '', 'demo': demo,
            'message': '已驗證可載入' if loaded else ('已設定；請驗證模型' if path.is_file() else f'尚未設定 {key}')}


def predict(kind,image,size):
    from .vision import NotReady
    model = load_model(kind)
    result=model.predict(source=image,imgsz=size,conf=.001,verbose=False,save=False,device='cpu')[0]
    if kind=='classifier':
        if result.probs is None:raise NotReady('分類模型未回傳類別機率')
        probs=result.probs.data.cpu().numpy()
        return {'classes':[{'name':str(result.names[i]),'confidence':float(p)} for i,p in enumerate(probs)]}
    if result.boxes is None:raise NotReady('偵測模型未回傳方框資料')
    return {'detections':[{'bbox':[float(v) for v in box.xyxy[0].cpu().numpy()],
                           'name':str(result.names[int(box.cls.item())]),'confidence':float(box.conf.item())}
                          for box in result.boxes]}
