"""Model setup selects verified official sources without network in unit tests."""
import json
import sys

from scripts import setup_models


def test_supervised_setup_configures_medium_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(setup_models, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['setup_models.py', '--supervised'])
    downloads = []

    def download(path, url, prefix=None):
        downloads.append((path.name, url, prefix))
        return 'test-sha256'

    monkeypatch.setattr(setup_models, 'download', download)
    assert setup_models.main() == 0
    manifest = json.loads((tmp_path / 'models' / 'sources.json').read_text())
    filename = 'efficientnet_v2_m-dc08266a.pth'
    assert manifest[filename]['architecture'] == 'efficientnet_v2_m'
    assert manifest[filename]['sha256'] == 'test-sha256'
    assert (filename, f'https://download.pytorch.org/models/{filename}', 'dc08266a') in downloads
    assert f'CLASSIFIER_MODEL_PATH={(tmp_path / "models" / filename).as_posix()}' in (tmp_path / '.env').read_text()


def test_setup_preserves_explicit_existing_model_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(setup_models, 'ROOT', tmp_path)
    (tmp_path / '.env').write_text('CLASSIFIER_MODEL_PATH=C:/trusted/custom-m.pt\n')
    setup_models.configure({'CLASSIFIER_MODEL_PATH': 'new.pth'})
    assert (tmp_path / '.env').read_text() == 'CLASSIFIER_MODEL_PATH=C:/trusted/custom-m.pt\n'
