"""Select idle NVIDIA cards and pin supervised workers by physical UUID."""
import csv
import io
import json
import os
import subprocess
import sys


def inference_device(device=None):
    """Require CUDA for every model entrypoint, regardless of launcher flags."""
    value = str(device if device is not None else
                os.getenv('INSPECTFLOW_INFERENCE_DEVICE', 'cuda:0')).strip()
    if value in ('auto', 'cuda'):
        value = 'cuda:0'
    elif value.isdigit():
        value = f'cuda:{value}'
    if not value.startswith('cuda:'):
        raise ValueError('此工作站限定 GPU 執行模型，請選擇 CUDA；不會改用 CPU。')
    if not value.startswith('cuda:') or not value[5:].isdigit():
        raise ValueError('模型執行裝置必須為 cuda:N。')
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise ValueError('CUDA 版 PyTorch 無法載入，請檢查模型環境；不會改用 CPU。') from exc
    if not torch.cuda.is_available():
        raise ValueError('CUDA GPU 不可用，請檢查 NVIDIA 驅動與 CUDA 版 PyTorch；不會改用 CPU。')
    if int(value[5:]) >= torch.cuda.device_count():
        raise ValueError('指定的 CUDA GPU 對目前程序不可見。')
    return value


def _query(option):
    try:
        result = subprocess.run(
            ['nvidia-smi', option, '--format=csv,noheader,nounits'],
            capture_output=True, text=True, check=True, timeout=5)
        return list(csv.reader(io.StringIO(result.stdout), skipinitialspace=True))
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError('無法確認 GPU 是否空閒，請檢查 nvidia-smi 與 NVIDIA 驅動後重試。') from exc


def _cuda_uuids():
    # Device-property queries initialize CUDA. Keep that context in a short-lived
    # child, otherwise our next idle check mistakes the API itself for GPU work.
    # Inherit both CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER: host ordinals alone
    # do not establish the device order visible to this Python environment.
    probe = (
        'import json, torch; '
        'print(json.dumps(["GPU-" + '
        'str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-") '
        'for i in range(torch.cuda.device_count())]))'
    )
    try:
        result = subprocess.run([sys.executable, '-c', probe],
                                capture_output=True, text=True, check=True, timeout=10)
        uuids = json.loads(result.stdout)
        if (not isinstance(uuids, list)
                or any(not isinstance(value, str) or not value.startswith('GPU-')
                       or len(value) <= 4 for value in uuids)
                or len(set(uuids)) != len(uuids)):
            raise ValueError('Invalid CUDA UUID mapping')
        return uuids
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError('無法確認 CUDA 可見裝置順序，請檢查 PyTorch 與 CUDA_VISIBLE_DEVICES 設定。') from exc


def _idle_gpus():
    cards = _query('--query-gpu=index,uuid,name,utilization.gpu')
    processes = _query('--query-compute-apps=gpu_uuid,pid')
    busy = {row[0].strip() for row in processes if row}
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    visible = None
    if mask is not None:
        tokens = [token.strip() for token in mask.split(',') if token.strip()]
        if tokens and all(token.startswith('GPU-') for token in tokens):
            # CUDA supports unique UUID prefixes as well as full UUIDs.
            visible = set()
            for token in tokens:
                matches = [row[1].strip() for row in cards if len(row) == 4 and row[1].strip().startswith(token)]
                if len(matches) != 1:
                    raise ValueError('無法確認 CUDA_VISIBLE_DEVICES 的 GPU UUID，請使用完整 UUID。')
                visible.update(matches)
        elif not tokens or tokens == ['-1']:
            visible = set()
        else:
            # CUDA ordinal ordering can differ from nvidia-smi physical indexes.
            visible = set(_cuda_uuids())
    idle = []
    for row in cards:
        if len(row) != 4:
            raise ValueError('無法確認 GPU 狀態：nvidia-smi 回傳格式不正確。')
        index, uuid, name, utilization = (value.strip() for value in row)
        if uuid in busy or (visible is not None and uuid not in visible):
            continue
        try:
            if int(utilization) == 0:
                idle.append({'index': int(index), 'uuid': uuid, 'name': name})
        except ValueError:
            continue  # Unknown telemetry cannot establish that the GPU is idle.
    return sorted(idle, key=lambda card: card['index'])


def select_idle_gpu():
    cards = _idle_gpus()
    if not cards:
        raise ValueError('目前沒有空閒 GPU（需無計算程序且使用率為 0%），請稍後重試；不會改用 CPU。')
    return cards[0]


def ensure_gpu_idle(uuid):
    if not any(card['uuid'] == uuid for card in _idle_gpus()):
        raise ValueError('選定的 GPU 已被占用或無法使用，請重新開始訓練以選擇空閒 GPU。')


def local_cuda_device(card):
    try:
        return f'cuda:{_cuda_uuids().index(card["uuid"])}'
    except ValueError as exc:
        raise ValueError('選定的 GPU 對目前程序不可見，請檢查 CUDA_VISIBLE_DEVICES。') from exc


def worker_environment(card=None):
    env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'}
    if card is not None:
        env['CUDA_VISIBLE_DEVICES'] = card['uuid']
    return env
