"""Offline EfficientNet V2-M training and versioned, weights-only checkpoints."""
import hashlib
import math
from pathlib import Path
import pickle
import random
import time

import cv2
import numpy as np
import torch

from .training_data import PREPROCESSING as DATA_PREPROCESSING, resize_roi
from . import gpu_selection

ARCHITECTURE = 'efficientnet_v2_m'
PREPROCESSING = 'full_roi_resize_linear_rgb_imagenet_normalize_v1'


def build_model(count):
    from torchvision.models import efficientnet_v2_m
    return efficientnet_v2_m(weights=None, num_classes=count)


def load_weights(model, state_dict):
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise ValueError('EfficientNet V2-M 權重架構或類別數不符；V2-S 權重無法直接轉用，請使用 V2-M 初始權重重新訓練') from exc


def resolve_device(value):
    device = torch.device(gpu_selection.inference_device(value))
    if device.type != 'cuda':
        raise ValueError('分類模型限定 CUDA GPU 執行；不會改用 CPU')
    return device


def normalize_batch(images, device):
    """Transfer decoded BGR bytes before RGB conversion and normalization."""
    tensor = images.to(resolve_device(device), non_blocking=True).flip(1).float().div_(255)
    mean = tensor.new_tensor([.485, .456, .406])[None, :, None, None]
    std = tensor.new_tensor([.229, .224, .225])[None, :, None, None]
    return (tensor - mean) / std


def image_tensor(image, size, device=None):
    # Preserve the checkpoint's OpenCV uint8 resizing contract. All floating
    # tensor preprocessing runs on the same CUDA device as the model.
    image = resize_roi(image, size)
    tensor = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0)
    return normalize_batch(tensor, resolve_device(device))[0]


def read_checkpoint(path):
    """None means legacy Ultralytics; native format errors must not fall back."""
    try:
        state = torch.load(path, map_location='cpu', weights_only=True)
    except pickle.UnpicklingError:
        if Path(path).suffix.lower() == '.pth':
            raise ValueError('EfficientNet 權重不是有效的 weights-only checkpoint') from None
        return None
    if not isinstance(state, dict):
        return None
    if 'architecture' in state and state['architecture'] != ARCHITECTURE:
        raise ValueError(f'分類 checkpoint 架構 {state["architecture"]} 不支援；請使用 EfficientNet V2-M 權重重新訓練')
    if state.get('architecture') == ARCHITECTURE:
        names = state.get('class_names')
        if (state.get('format_version') != 1 or state.get('preprocessing') != PREPROCESSING
                or not isinstance(names, list) or len(names) < 2
                or not all(isinstance(n, str) and n.strip() for n in names)
                or len(names) != len(set(names))
                or not isinstance(state.get('size'), int)
                or not 32 <= state['size'] <= 2048 or state['size'] % 32
                or not isinstance(state.get('state_dict'), dict)):
            raise ValueError('EfficientNet checkpoint 格式、類別或前處理契約不符')
        return state
    # The final M convolution distinguishes unversioned TorchVision M weights
    # from S (no stage 8) and L (640 input channels). Loading remains strict.
    if 'features.0.0.weight' in state and 'classifier.1.weight' in state:
        if tuple(getattr(state.get('features.8.0.weight'), 'shape', ())) != (1280, 512, 1, 1):
            raise ValueError('分類初始權重不是 EfficientNet V2-M；V2-S 權重無法直接轉用，請使用 V2-M 初始權重重新訓練')
        from torchvision.models import EfficientNet_V2_M_Weights
        return {'architecture': ARCHITECTURE, 'format_version': 1,
                'state_dict': state, 'class_names': list(EfficientNet_V2_M_Weights.IMAGENET1K_V1.meta['categories']),
                'preprocessing': PREPROCESSING, 'size': None, 'pretrained': True}
    return None


def save_checkpoint(path, model, names, size):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save({'architecture': ARCHITECTURE, 'format_version': 1,
                'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'class_names': list(names), 'size': size, 'preprocessing': PREPROCESSING}, temporary)
    temporary.replace(path)


class Classifier:
    task = 'classify'

    def __init__(self, checkpoint, device):
        self.device = resolve_device(device)
        self.model = build_model(len(checkpoint['class_names']))
        load_weights(self.model, checkpoint['state_dict'])
        self.model.eval().requires_grad_(False).to(self.device)
        self.names = dict(enumerate(checkpoint['class_names']))
        self.size = checkpoint['size']

    def classify(self, image, size):
        if self.size is not None and self.size != size:
            raise ValueError('輸入尺寸與分類 checkpoint 不符，請使用保存的訓練尺寸')
        gpu_selection.inference_device(str(self.device))
        if any(tensor.device != self.device
               for tensors in (self.model.parameters(), self.model.buffers())
               for tensor in tensors):
            raise ValueError('分類模型未位於指定 CUDA GPU，請重新載入模型')
        with torch.inference_mode():
            probs = self.model(image_tensor(image, size, self.device).unsqueeze(0)).softmax(1)[0].cpu().tolist()
        return {'classes': [{'name': self.names[i], 'confidence': p} for i, p in enumerate(probs)]}


def load_adapter(path, device=None):
    device = gpu_selection.inference_device(device)
    checkpoint = read_checkpoint(path)
    return Classifier(checkpoint, device) if checkpoint is not None else None


class RoiDataset(torch.utils.data.Dataset):
    def __init__(self, root, split, names, size):
        self.size = size
        self.samples = [(path, index) for index in range(len(names))
                        for path in sorted((Path(root) / split / f'class_{index:06d}').glob('*.png'))]
        if not self.samples:
            raise ValueError('分類資料快照沒有圖片')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        image = resize_roi(image, self.size)
        return torch.from_numpy(image.transpose(2, 0, 1).copy()), label


def train(config, dataset, output, checkpoint, check_cancel, progress):
    started = time.time()
    device = resolve_device(gpu_selection.inference_device(config.get('device', 'cuda')))
    seed = config.get('seed', 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    names, size = dataset['class_names'], int(config.get('size', 256))
    model = build_model(len(checkpoint['class_names']))
    load_weights(model, checkpoint['state_dict'])
    # A new task always receives a fresh head, even if the number of classes matches.
    new_model = build_model(len(names))
    backbone = {k: v for k, v in model.state_dict().items() if not k.startswith('classifier.')}
    missing = new_model.load_state_dict(backbone, strict=False)
    if set(missing.missing_keys) != {'classifier.1.weight', 'classifier.1.bias'} or missing.unexpected_keys:
        raise ValueError('EfficientNet 初始權重架構不符')
    del model, checkpoint
    model = new_model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get('learning_rate', .001)))
    loss_fn = torch.nn.CrossEntropyLoss()
    batch = int(config.get('batch', 8))
    loaders = {split: torch.utils.data.DataLoader(
        RoiDataset(dataset['directory'], split, names, size), batch_size=batch,
        shuffle=split == 'train', num_workers=0, drop_last=False, pin_memory=True)
        for split in ('train', 'val')}
    epochs, patience = int(config.get('epochs', 50)), int(config.get('patience', 10))
    best_score, selected_epoch, best_metrics = -math.inf, None, {}
    selected = Path(output) / 'selected.pt'
    completed = 0
    for epoch in range(1, epochs + 1):
        check_cancel()
        progress('training', epoch - 1)
        model.train()
        # BatchNorm cannot estimate variance from a final singleton batch.
        train_loss, total = 0., 0
        for images, targets in loaders['train']:
            check_cancel()
            if len(images) == 1:
                for layer in model.modules():
                    if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                        layer.eval()
            else:
                model.train()
            images = normalize_batch(images, device)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), targets)
            if not torch.isfinite(loss):
                raise ValueError('分類訓練 loss 非有限數值；不發布權重')
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(targets)
            total += len(targets)
            check_cancel()
        model.eval()
        correct, count, val_loss = 0, 0, 0.
        with torch.inference_mode():
            for images, targets in loaders['val']:
                check_cancel()
                images = normalize_batch(images, device)
                targets = targets.to(device, non_blocking=True)
                logits = model(images)
                loss = loss_fn(logits, targets)
                if not torch.isfinite(loss):
                    raise ValueError('分類驗證 loss 非有限數值；不發布權重')
                correct += int((logits.argmax(1) == targets).sum().item())
                count += len(targets)
                val_loss += loss.item() * len(targets)
        score = correct / count
        metrics = {'metrics/accuracy_top1': score, 'train/loss': train_loss / total, 'val/loss': val_loss / count}
        if score > best_score:
            check_cancel()
            save_checkpoint(selected, model, names, size)
            best_score, selected_epoch, best_metrics = score, epoch, metrics
        completed = epoch
        progress('validation', epoch, metrics)
        if patience and epoch - selected_epoch >= patience:
            break
    check_cancel()
    del model, new_model, optimizer
    verified = Classifier(read_checkpoint(selected), device)
    if list(verified.names.values()) != names:
        raise ValueError('分類產物類別驗證失敗')
    return {'status': 'completed', 'method': 'classifier', 'architecture': ARCHITECTURE,
            'checkpoint_path': str(selected), 'checkpoint_sha256': hashlib.sha256(selected.read_bytes()).hexdigest(),
            'class_names': names, 'metrics': best_metrics, 'selection_metric': 'metrics/accuracy_top1',
            'selected_epoch': selected_epoch, 'completed_epochs': completed,
            'selection_tie_break': 'earliest_epoch', 'preprocessing': PREPROCESSING,
            'dataset_preprocessing': DATA_PREPROCESSING, 'counts': dataset['counts'],
            'elapsed_seconds': round(time.time() - started, 3)}
