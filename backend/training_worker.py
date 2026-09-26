"""Isolated, cancellable Ultralytics training from local trusted checkpoints.

Run with ``python -m backend.training_worker --request request.json``. The API
owns the process lifecycle and publication; this worker only produces a candidate.
"""

import argparse
from copy import copy
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import sys
import time

from .training_data import PREPROCESSING
from .runtime_io import atomic_json, transient_sharing_error
from .yolo_augmentation import yolo_augmentation_options, configure_hsv_probability


class TrainingCancelled(RuntimeError):
    pass


def numeric_metrics(value):
    result = {}
    for key, item in (value or {}).items():
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            result[str(key)] = number
    return result


def validate_request(request):
    method = request.get('method')
    if method not in ('classifier', 'detector'):
        raise ValueError('不支援的監督式訓練方法')
    config = request.get('config') or {}
    from .gpu_selection import inference_device
    config['device'] = inference_device(config.get('device', 'cuda'))
    if not config['device'].startswith('cuda:'):
        raise ValueError('模型訓練限定 CUDA GPU 執行；不會改用 CPU')
    yolo_augmentation_options(method, config.get('augmentations', []))
    path = Path(config.get('model_path') or '')
    if not path.is_file() or path.suffix.lower() not in ('.pt', '.pth'):
        raise ValueError('請提供可信任且存在的本機 .pt／.pth 初始權重；不會自動下載模型')
    size = int(config.get('size', 256))
    if not 32 <= size <= 2048 or size % 32:
        raise ValueError('輸入尺寸必須介於 32 到 2048，且為 32 的倍數')
    for key, low, high, default in (
        ('epochs', 1, 10000, 50), ('batch', 1, 512, 8), ('patience', 0, 10000, 10),
        ('seed', 0, 2147483647, 0),
    ):
        value = config.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f'訓練參數 {key} 必須介於 {low} 到 {high}')
    learning_rate = float(config.get('learning_rate', 0.001))
    if not math.isfinite(learning_rate) or not 0 < learning_rate <= 1:
        raise ValueError('learning_rate 必須大於 0 且不超過 1')
    dataset = request.get('dataset') or {}
    if dataset.get('method') != method or dataset.get('preprocessing') != PREPROCESSING:
        raise ValueError('訓練資料方法／前處理契約不符，請重新準備資料')
    if dataset.get('size') != size:
        raise ValueError('訓練資料尺寸與模型輸入尺寸不同')
    if not dataset.get('class_names') or not all(dataset.get('counts', {}).get(k) for k in ('train', 'validation')):
        raise ValueError('訓練資料缺少類別、訓練集或驗證集')
    root = Path(dataset.get('directory') or '')
    data_path = Path(dataset.get('data_path') or '')
    if not root.is_dir() or not data_path.exists():
        raise ValueError('訓練資料快照已遺失')
    for split in ('train', 'val'):
        split_path = root / split if method == 'classifier' else root / 'images' / split
        if not split_path.is_dir():
            raise ValueError('訓練資料缺少 train 或 val 目錄')
    return method, config, dataset


def run_training(request):
    output = Path(request['output_dir']).resolve()
    output.mkdir(parents=True, exist_ok=True)
    progress_path = Path(request.get('progress_path') or output / 'progress.json')
    cancel_path = Path(request.get('cancel_path') or output / 'cancel')
    started = time.time()
    epochs = 50
    progress_warning = False

    def check_cancel(*_):
        if cancel_path.exists():
            raise TrainingCancelled('訓練已取消；未發布檢測版本')

    def write_progress(value):
        nonlocal progress_warning
        try:
            atomic_json(progress_path, value)
        except OSError as exc:
            if not transient_sharing_error(exc):
                raise
            # Progress is a replaceable observation. A busy UI/AV reader must
            # never invalidate training or its durable checkpoint/result.
            if not progress_warning:
                logging.getLogger(__name__).warning(
                    'Training progress snapshot is temporarily locked; training continues: %s', exc)
                progress_warning = True

    def progress(stage, epoch=0, metrics=None):
        check_cancel()
        write_progress({
            'stage': stage, 'progress': min(epoch, epochs), 'total': epochs,
            'epoch': epoch, 'metrics': numeric_metrics(metrics),
            'elapsed_seconds': round(time.time() - started, 3),
        })

    try:
        check_cancel()
        method, config, dataset = validate_request(request)
        if request.get('gpu'):
            from .gpu_selection import ensure_gpu_idle
            ensure_gpu_idle(request['gpu']['uuid'])
        epochs = config.get('epochs', 50)
        progress('loading_model')
        if method == 'classifier':
            from .efficientnet import read_checkpoint, train
            native = read_checkpoint(config['model_path'])
            if native is not None:
                result = train(config, dataset, output, native, check_cancel, progress)
                progress('completed', result['completed_epochs'], result['metrics'])
                atomic_json(output / 'result.json', result)
                return result
        # Keep optional integrations and all generated settings within this job.
        # No hub, dataset, AMP-test model, dependency or font downloads are needed.
        os.environ['YOLO_OFFLINE'] = 'true'
        os.environ['YOLO_AUTOINSTALL'] = 'false'
        os.environ['YOLO_CONFIG_DIR'] = str(output / 'ultralytics_config')
        from ultralytics import YOLO, __version__ as ultralytics_version
        from packaging.version import Version
        # Older task assigners can recover CUDA OOM by computing targets on
        # CPU. Require the locally verified GPU-only recovery implementation.
        if method == 'detector' and Version(ultralytics_version) < Version('8.4.161'):
            raise ValueError('GPU 偵測訓練需要 Ultralytics 8.4.161 以上版本，避免舊版在顯存不足時改用 CPU')
        from ultralytics.cfg import DEFAULT_CFG_DICT
        from ultralytics.data import ClassificationDataset
        from ultralytics.models.yolo.classify import ClassificationTrainer, ClassificationValidator
        from ultralytics.models.yolo.detect import DetectionTrainer
        from ultralytics.utils import SETTINGS
        from ultralytics.utils.torch_utils import strip_optimizer
        import torchvision.transforms as transforms

        SETTINGS.update({key: False for key in (
            'sync', 'clearml', 'comet', 'dvc', 'mlflow', 'raytune', 'tensorboard', 'wandb'
        ) if key in SETTINGS})

        # Both dataset export and inference resize with OpenCV INTER_LINEAR.
        # Dataset images already have the exact size, so ToTensor cannot crop ROI.
        class FullRoiDataset(ClassificationDataset):
            def __init__(self, root, args, augment=False, prefix=''):
                super().__init__(root, args, augment, prefix)
                self.torch_transforms = transforms.Compose([transforms.ToTensor()])

        class FullRoiValidator(ClassificationValidator):
            def build_dataset(self, img_path):
                return FullRoiDataset(img_path, self.args, augment=False, prefix='val')

        selection_metric = 'metrics/accuracy_top1' if method == 'classifier' else 'metrics/mAP50-95(B)'
        root = Path(dataset['directory']).resolve()
        class_names = dataset['class_names']

        class LocalDatasetTrainer:
            def get_dataset(self):
                # Bypass auto dataset discovery/download, filename-derived names,
                # font downloads and fallback from validation to test.
                data = {
                    'path': root, 'names': dict(enumerate(class_names)),
                    'nc': len(class_names), 'channels': 3, 'test': None,
                }
                for split in ('train', 'val'):
                    data[split] = str(root / split if method == 'classifier' else root / 'images' / split)
                if method == 'detector':
                    data['yaml_file'] = dataset['data_path']
                return data

            def validate(self):
                check_cancel()
                metrics = self.validator(self)
                score = float(metrics.get(selection_metric, float('nan')))
                if not math.isfinite(score):
                    raise RuntimeError(f'驗證未回傳有效 {selection_metric}；不能選擇 checkpoint')
                metrics.pop('fitness', None)
                if self.best_fitness is None or score > self.best_fitness:
                    self.best_fitness = score
                return metrics, score

            def final_eval(self):
                # Every candidate was evaluated on val during its own epoch.
                # Avoid Ultralytics' independent data rediscovery/final val and
                # its overwritten final-epoch metrics. We publish selected metrics.
                check_cancel()

        class FullRoiTrainer(LocalDatasetTrainer, ClassificationTrainer):
            def build_dataset(self, img_path, mode='train', batch=None):
                return FullRoiDataset(img_path, self.args, augment=mode == 'train', prefix=mode)

            def get_validator(self):
                return FullRoiValidator(self.test_loader, self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

        class LocalDetectionTrainer(LocalDatasetTrainer, DetectionTrainer):
            def get_model(self, cfg=None, weights=None, verbose=True):
                import torch
                from .gpu_selection import inference_device
                # Ultralytics executes a stride-probing forward in its model
                # constructor, before the trainer's later model.to(device).
                # Keep that forward on the requested GPU as well as training.
                device = inference_device(str(self.device))
                if weights is not None:
                    # Class-name remapping indexes source weights on this device.
                    weights = weights.to(device)
                with torch.device(device):
                    return super().get_model(cfg=cfg, weights=weights, verbose=verbose)

            def build_dataset(self, img_path, mode='train', batch=None):
                # Only explicitly configured augmentation should run, regardless
                # of whether the optional Albumentations package is installed.
                self.args.augmentations = []
                built = super().build_dataset(img_path, mode, batch)
                if mode == 'train':
                    configure_hsv_probability(built, config.get('augmentations', []))
                return built


        model = YOLO(str(Path(config['model_path']).resolve()))
        expected = 'classify' if method == 'classifier' else 'detect'
        if model.task != expected:
            raise ValueError('初始模型工作類型不符，請選擇對應的分類／偵測模型')
        # Remove third-party upload integrations; only local lifecycle callbacks.
        from ultralytics.utils.callbacks.base import get_default_callbacks
        model.callbacks = get_default_callbacks()
        best = {'score': -math.inf, 'epoch': None, 'metrics': {}}
        checkpoint = output / 'selected.pt'

        def on_epoch_start(trainer):
            if trainer.device.type != 'cuda' or any(
                    parameter.device.type != 'cuda' for parameter in trainer.model.parameters()):
                raise RuntimeError('模型訓練未在 CUDA GPU 執行；已停止工作，不會改用 CPU')
            progress('training', trainer.epoch)

        def on_model_save(trainer):
            check_cancel()
            metrics = numeric_metrics(trainer.metrics)
            score = metrics.get(selection_metric)
            if score is None:
                raise RuntimeError('缺少 checkpoint 驗證分數')
            # Highest primary validation metric; earliest epoch wins exact ties.
            if score > best['score']:
                if not Path(trainer.last).is_file():
                    raise RuntimeError('訓練未產生有效 checkpoint')
                shutil.copy2(trainer.last, checkpoint)
                best.update(score=score, epoch=trainer.epoch + 1, metrics=metrics)
            progress('validation', trainer.epoch + 1, metrics)

        model.add_callback('on_train_epoch_start', on_epoch_start)
        model.add_callback('on_train_batch_start', check_cancel)
        model.add_callback('on_train_batch_end', check_cancel)
        model.add_callback('on_val_batch_start', check_cancel)
        model.add_callback('on_model_save', on_model_save)
        # Simple transforms are materialized; native YOLO mixing/color nodes
        # run randomly inside the train loader on every epoch, never on val.
        native_augmentation = yolo_augmentation_options(method, config.get('augmentations', []), supported=DEFAULT_CFG_DICT)
        model.train(
            trainer=FullRoiTrainer if method == 'classifier' else LocalDetectionTrainer,
            data=dataset['data_path'], imgsz=int(config.get('size', 256)),
            epochs=epochs, batch=int(config.get('batch', 8)),
            lr0=float(config.get('learning_rate', .001)), optimizer='AdamW',
            patience=int(config.get('patience', 10)), seed=int(config.get('seed', 0)),
            device=config.get('device', 'cuda'), workers=0, deterministic=True,
            project=str(output), name='run', exist_ok=False,
            pretrained=True, resume=False, val=True, save=True,
            plots=False, verbose=False, amp=False, cache=False,
            **native_augmentation,
            copy_paste=0, degrees=0, translate=0, scale=0,
            shear=0, perspective=0, flipud=0, fliplr=0,
            erasing=0, auto_augment=None,
        )
        check_cancel()
        if best['epoch'] is None or not checkpoint.is_file():
            raise RuntimeError('沒有完成驗證的 checkpoint；不會發布模型')
        # Stores only standard Ultralytics/TorchVision classes, never the local
        # trainer/validator classes. Exact original class labels are model.names.
        strip_optimizer(checkpoint)
        verified = YOLO(str(checkpoint))
        actual_names = [str(verified.names[i]) for i in range(len(class_names))]
        if verified.task != expected or actual_names != class_names:
            raise RuntimeError('訓練產物的工作類型／類別映射驗證失敗')
        check_cancel()
        result = {
            'status': 'completed', 'method': method,
            'checkpoint_path': str(checkpoint),
            'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'class_names': class_names, 'metrics': best['metrics'],
            'selection_metric': selection_metric, 'selected_epoch': best['epoch'],
            'selection_tie_break': 'earliest_epoch', 'preprocessing': PREPROCESSING,
            'counts': dataset['counts'], 'elapsed_seconds': round(time.time() - started, 3),
        }
        completed_epochs = int(model.trainer.epoch) + 1
        result['completed_epochs'] = completed_epochs
        progress('completed', completed_epochs, best['metrics'])
        atomic_json(output / 'result.json', result)
        return result
    except Exception as exc:
        cancelled = isinstance(exc, TrainingCancelled) or cancel_path.exists()
        result = {
            'status': 'cancelled' if cancelled else 'failed',
            'error': '訓練已取消；未發布檢測版本' if cancelled else str(exc),
            'error_type': type(exc).__name__,
            'elapsed_seconds': round(time.time() - started, 3),
        }
        atomic_json(output / 'result.json', result)
        write_progress({'stage': result['status'], 'progress': 0, 'total': epochs, **result})
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', required=True, type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding='utf-8'))
    from .processes import monitor_worker
    stop_monitor = monitor_worker(request)
    try:
        result = run_training(request)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 0 if result['status'] == 'completed' else 2
    finally:
        stop_monitor()


if __name__ == '__main__':
    sys.exit(main())
