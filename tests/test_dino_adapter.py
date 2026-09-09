"""Architecture integration only: random tiny weights are NOT defect-quality evidence."""
import numpy as np
import pytest


def test_incomplete_model_directory_is_not_ready(tmp_path, monkeypatch):
    from backend.vision import DinoExtractor
    monkeypatch.setenv('DINO_MODEL_PATH', str(tmp_path))
    (tmp_path / 'README.md').write_text('Model documentation')
    assert not DinoExtractor().status()['configured']


def test_model_status_does_not_report_old_loaded_model(tmp_path, monkeypatch):
    from backend.vision import DinoExtractor
    monkeypatch.setenv('DINO_MODEL_PATH', str(tmp_path))
    extractor = DinoExtractor()
    extractor.model = object()
    extractor.key = 'previous-model'
    assert not extractor.status()['loaded']


def test_real_dinov3_architecture_patch_extraction(tmp_path,monkeypatch):
    monkeypatch.setenv('INSPECTFLOW_DATA',str(tmp_path/'data'))
    torch=pytest.importorskip('torch')
    transformers=pytest.importorskip('transformers')
    from backend.vision import DinoExtractor
    torch.manual_seed(7)
    config=transformers.DINOv3ViTConfig(hidden_size=32,intermediate_size=64,num_hidden_layers=1,
        num_attention_heads=2,num_register_tokens=4,image_size=64,patch_size=16)
    model=transformers.DINOv3ViTModel(config)
    model.save_pretrained(tmp_path)
    processor=transformers.DINOv3ViTImageProcessor()
    processor.save_pretrained(tmp_path)
    monkeypatch.setenv('DINO_MODEL_PATH',str(tmp_path))
    extractor=DinoExtractor()
    rng=np.random.default_rng(8);image=rng.integers(0,255,(80,120,3),dtype=np.uint8)
    feature=extractor.extract(image,64)
    assert feature.shape==(4,4,32)
    np.testing.assert_allclose(np.linalg.norm(feature,axis=-1),1,atol=1e-5)
    score=extractor.compare(image,image,64)
    assert score.shape==(80,120) and float(score.max())<1e-5
    assert extractor.status()['loaded']
    # Cached reference features are reloadable without pickle.
    fresh=DinoExtractor();reloaded=fresh.compare(image,image,64)
    np.testing.assert_allclose(score,reloaded,atol=1e-5)
