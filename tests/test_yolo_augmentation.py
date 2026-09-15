"""YOLO native augmentation is configured from detector-only workflow nodes."""
import cv2
import numpy as np
import pytest

from backend.contracts import NodeData, validate_flow
from backend.training_data import prepare_dataset
from test_augmentation import augmented_flow


@pytest.mark.parametrize('kind', ['augment_mosaic', 'augment_mixup', 'augment_cutmix', 'augment_hsv'])
def test_yolo_nodes_are_detector_only(kind):
    flow = augmented_flow('detector', before='train_detector')
    flow.nodes[-1].data = NodeData(kind=kind)
    assert any(n.data.kind == kind for n in validate_flow(flow))
    flow = augmented_flow('classifier')
    flow.nodes[-1].data = NodeData(kind=kind)
    with pytest.raises(ValueError, match='YOLO'):
        validate_flow(flow)


def test_yolo_options_map_probabilities_and_reject_unsupported_cutmix():
    from backend.yolo_augmentation import yolo_augmentation_options
    operations = [NodeData(kind='augment_mosaic', augment_probability=.7).model_dump(),
                  NodeData(kind='augment_mixup', augment_probability=.2).model_dump(),
                  NodeData(kind='augment_cutmix', augment_probability=.3).model_dump(),
                  NodeData(kind='augment_hsv', hsv_h=.02, hsv_s=.4, hsv_v=.3).model_dump()]
    args = yolo_augmentation_options('detector', operations)
    assert args == {'mosaic': .7, 'mixup': .2, 'cutmix': .3, 'hsv_h': .02, 'hsv_s': .4, 'hsv_v': .3, 'close_mosaic': 0}
    with pytest.raises(ValueError, match='cutmix'):
        yolo_augmentation_options('detector', operations, supported=set(args) - {'cutmix'})
    with pytest.raises(ValueError, match='YOLO'):
        yolo_augmentation_options('classifier', operations)
    assert all(value == 0 for value in yolo_augmentation_options('detector', []).values())


def dataset(tmp_path, operations):
    rows = []
    rng = np.random.default_rng(42)
    for i in range(6):
        path = tmp_path / f'{i}.png'
        cv2.imwrite(str(path), rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
        rows.append({'image_path': str(path), 'split': 'train' if i < 4 else 'validation',
                     'target': {'boxes': [{'label': 'part', 'x': .1, 'y': .2, 'w': .3, 'h': .4}]}})
    return prepare_dataset('detector', rows, tmp_path/'dataset', {'size':64, 'augmentations':operations})


def test_native_nodes_do_not_generate_offline_copies(tmp_path):
    operations = [NodeData(kind='augment_mosaic').model_dump(), NodeData(kind='augment_cutmix').model_dump()]
    result = dataset(tmp_path, operations)
    assert result['counts']['train'] == 4 and result['counts']['validation'] == 2
    assert result['augmentation']['added'] == 0
    assert result['augmentation']['yolo_training']['mosaic'] > 0
    assert result['augmentation']['yolo_training']['cutmix'] > 0


def test_real_ultralytics_train_pipeline_uses_selected_native_transforms(tmp_path, monkeypatch):
    monkeypatch.setenv('YOLO_OFFLINE', 'true')
    monkeypatch.setenv('YOLO_CONFIG_DIR', str(tmp_path/'settings'))
    pytest.importorskip('ultralytics')
    from ultralytics.cfg import get_cfg
    from ultralytics.data.dataset import YOLODataset
    from backend.yolo_augmentation import yolo_augmentation_options
    operations = [NodeData(kind=kind, augment_probability=1).model_dump() for kind in ('augment_mosaic','augment_mixup','augment_cutmix','augment_hsv')]
    result = dataset(tmp_path, operations)
    overrides = {**yolo_augmentation_options('detector', operations), 'imgsz':64,
                 'degrees':0, 'translate':0, 'scale':0, 'shear':0, 'perspective':0, 'fliplr':0, 'flipud':0, 'copy_paste':0}
    hyp = get_cfg(overrides=overrides)
    hyp.augmentations = []
    data = {'names':{0:'part'}, 'nc':1, 'channels':3}
    train = YOLODataset(img_path=str(tmp_path/'dataset/images/train'), imgsz=64, batch_size=2, augment=True, hyp=hyp, data=data)
    validation = YOLODataset(img_path=str(tmp_path/'dataset/images/val'), imgsz=64, batch_size=2, augment=False, hyp=get_cfg(overrides=overrides), data=data)
    transforms = train.transforms.transforms
    by_name = {type(item).__name__:item for item in transforms}
    assert by_name['MixUp'].p == 1 and by_name['CutMix'].p == 1
    assert by_name['RandomHSV'].hgain == .015
    assert all(type(t).__name__ not in ('Mosaic', 'MixUp', 'CutMix', 'RandomHSV') for t in validation.transforms.transforms)
    for index in range(4):
        sample = train[index]
        assert sample['img'].shape == (3,64,64)
        assert sample['cls'].shape[0] == sample['bboxes'].shape[0]
        assert sample['bboxes'].isfinite().all()
        assert (sample['bboxes'] >= 0).all() and (sample['bboxes'] <= 1).all()


def test_hsv_probability_wraps_actual_transform_only_for_selected_images(tmp_path, monkeypatch):
    import random
    from types import SimpleNamespace
    from backend.yolo_augmentation import configure_hsv_probability
    monkeypatch.setenv('YOLO_CONFIG_DIR', str(tmp_path/'settings'))
    pytest.importorskip('ultralytics')
    from ultralytics.data.augment import RandomHSV, Compose
    image = np.full((8,8,3), (30,80,180), np.uint8)
    transform = RandomHSV(.2,.8,.8)
    source = SimpleNamespace(transforms=Compose([transform]))
    configure_hsv_probability(source, [{'kind':'augment_hsv','augment_probability':.25}])
    monkeypatch.setattr(random, 'random', lambda: .5)
    np.testing.assert_array_equal(source.transforms({'img':image.copy()})['img'], image)
    monkeypatch.setattr(random, 'random', lambda: .1)
    np.random.seed(23)
    assert not np.array_equal(source.transforms({'img':image.copy()})['img'], image)
