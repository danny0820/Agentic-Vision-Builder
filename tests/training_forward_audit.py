"""Test-only worker wrapper auditing YOLO constructor and training forwards."""
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import torch
from ultralytics.nn.tasks import DetectionModel


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    request_path = Path(sys.argv[sys.argv.index('--request') + 1])
    request = json.loads(request_path.read_text(encoding='utf-8'))
    requested = str(request['config']['device'])
    require_cuda = requested.startswith('cuda') or requested.isdigit()
    observations = {'construction': set(), 'execution': set()}
    constructing = set()
    original_init = DetectionModel.__init__
    original_forward = DetectionModel.forward

    def audited_init(model, *args, **kwargs):
        constructing.add(id(model))
        try:
            original_init(model, *args, **kwargs)
        finally:
            constructing.remove(id(model))

    def audited_forward(model, value, *args, **kwargs):
        tensor = value['img'] if isinstance(value, dict) else value
        assert isinstance(tensor, torch.Tensor)
        phase = 'construction' if id(model) in constructing else 'execution'
        observations[phase].add(str(tensor.device))
        if require_cuda:
            assert tensor.is_cuda, f'{phase} forward input is on {tensor.device}'
            assert next(model.parameters()).is_cuda, f'{phase} model is not on CUDA'
        return original_forward(model, value, *args, **kwargs)

    try:
        with patch.object(DetectionModel, '__init__', audited_init), patch.object(
                DetectionModel, 'forward', audited_forward):
            runpy.run_module('backend.training_worker', run_name='__main__')
    finally:
        request_path.with_name('forward_devices.json').write_text(
            json.dumps({key: sorted(values) for key, values in observations.items()}), encoding='utf-8')


if __name__ == '__main__':
    main()
