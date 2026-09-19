"""Preloaded session models avoid repeated weight reads while preserving results."""

from types import SimpleNamespace

import numpy as np
import pytest

from backend import supervised
from backend.vision import NotReady


class BrightnessAdapter:
    """Controlled adapter data exercises the production prediction interface."""
    task = 'classify'

    def __init__(self):
        self.calls = []

    def classify(self, image, size):
        self.calls.append((image.shape, size))
        probability = float(image.mean()) / 255
        return {'classes': [{'name': 'bright', 'confidence': probability},
                            {'name': 'dark', 'confidence': 1 - probability}]}


def test_three_session_predictions_use_one_load_and_preserve_adapter_results(monkeypatch):
    model = BrightnessAdapter()
    loads = []

    def load(kind, model_path=None, device='cpu'):
        loads.append((kind, model_path, device))
        return model

    monkeypatch.setattr(supervised, 'load_model', load)
    loaded = supervised.load_model('classifier', '/weights/trusted.pt', 'cpu')
    results = [supervised.predict('classifier', np.full((8, 12, 3), value, np.uint8),
                                 224, '/weights/trusted.pt', loaded_model=loaded)
               for value in (0, 255, 51)]
    assert [item['classes'] for item in results] == [
        [{'name': 'bright', 'confidence': 0.}, {'name': 'dark', 'confidence': 1.}],
        [{'name': 'bright', 'confidence': 1.}, {'name': 'dark', 'confidence': 0.}],
        [{'name': 'bright', 'confidence': .2}, {'name': 'dark', 'confidence': .8}],
    ]
    assert loads == [('classifier', '/weights/trusted.pt', 'cpu')]
    assert model.calls == [((8, 12, 3), 224)] * 3


def test_omitting_preloaded_model_preserves_legacy_load_entry_point(monkeypatch):
    calls = []
    model = BrightnessAdapter()

    def load(*args):
        calls.append(args)
        return model

    monkeypatch.setattr(supervised, 'load_model', load)
    result = supervised.predict('classifier', np.full((2, 2, 3), 255, np.uint8), 224)
    assert result['classes'][0] == {'name': 'bright', 'confidence': 1.}
    assert calls == [('classifier',)]


@pytest.mark.parametrize('kind, model', [
    ('detector', BrightnessAdapter()),
    ('classifier', SimpleNamespace(task='detect')),
    ('classifier', SimpleNamespace()),
    ('unsupported', BrightnessAdapter()),
])
def test_preloaded_model_task_mismatch_is_rejected(kind, model):
    with pytest.raises(NotReady, match='類型'):
        supervised.predict(kind, np.zeros((8, 8, 3), np.uint8), 224, loaded_model=model)
