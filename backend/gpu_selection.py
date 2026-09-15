"""Select idle NVIDIA cards and pin supervised workers by physical UUID."""
import csv
import io
import os
import subprocess


def _query(option):
    try:
        result = subprocess.run(
            ['nvidia-smi', option, '--format=csv,noheader,nounits'],
            capture_output=True, text=True, check=True, timeout=5)
        return list(csv.reader(io.StringIO(result.stdout), skipinitialspace=True))
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError('無法確認 GPU 是否空閒，請檢查 nvidia-smi 與 NVIDIA 驅動後重試。') from exc


def _cuda_uuids():
    import torch
    return ['GPU-' + str(torch.cuda.get_device_properties(index).uuid).removeprefix('GPU-')
            for index in range(torch.cuda.device_count())]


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
        raise ValueError('目前沒有空閒 GPU（需無計算程序且使用率為 0%），請稍後重試或手動選擇 CPU。')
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
