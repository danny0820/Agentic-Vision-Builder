"""Dataset tests validate labels, split leakage and exact ROI preservation."""

import json

import cv2
import numpy as np
import pytest

from backend.training_data import PREPROCESSING, prepare_dataset


def sample(tmp_path, index, split, label='normal', *, boxes=None, reviewed=True):
    image = np.zeros((40, 96, 3), np.uint8)
    image[:, :] = (index * 13 + 1, 60, 180)
    image[:, :8] = (0, 0, 255)
    image[:, -8:] = (255, 0, 0)
    path = tmp_path / f'input-{index}.png'
    cv2.imwrite(str(path), image)
    return {'id': str(index), 'image_path': str(path), 'split': split, 'annotation': {
        'label': 'unknown', 'classification_label': label,
        'detection_reviewed': reviewed, 'boxes': boxes or [],
    }}


def classifier_samples(tmp_path):
    return [sample(tmp_path, index, split, label)
            for index, (split, label) in enumerate([
                ('train', '../損傷'), ('train', 'A:normal'),
                ('validation', '../損傷'), ('validation', 'A:normal'),
            ])]


def test_classification_export_keeps_explicit_classes_and_full_roi(tmp_path):
    samples = classifier_samples(tmp_path)
    output = tmp_path / 'dataset'
    data = prepare_dataset('classifier', samples, output, {'size': 64})
    assert data['class_names'] == ['../損傷', 'A:normal']
    assert data['preprocessing'] == PREPROCESSING
    assert data['counts']['train'] == data['counts']['validation'] == 2
    assert sorted(p.name for p in (output / 'train').iterdir()) == ['class_000000', 'class_000001']
    copied = cv2.imread(str(next((output / 'train' / 'class_000000').glob('*.png'))))
    original = cv2.imread(samples[0]['image_path'])
    np.testing.assert_array_equal(copied, cv2.resize(original, (64, 64)))
    assert copied[32, 0].tolist() == [0, 0, 255]
    assert copied[32, -1].tolist() == [255, 0, 0]


@pytest.mark.parametrize('bad_split', ['test', 'calibration', 'reference', 'unknown'])
def test_training_never_reuses_test_or_other_splits(tmp_path, bad_split):
    samples = classifier_samples(tmp_path)
    samples[0]['split'] = bad_split
    with pytest.raises(ValueError, match='train 與 validation'):
        prepare_dataset('classifier', samples, tmp_path / 'dataset', {'size': 64})


def test_quality_does_not_substitute_for_missing_classification_label(tmp_path):
    samples = classifier_samples(tmp_path)
    samples[0]['annotation'].update(label='OK', classification_label=None)
    with pytest.raises(ValueError, match='明確類別'):
        prepare_dataset('classifier', samples, tmp_path / 'dataset', {'size': 64})


def test_per_class_validation_coverage_is_required(tmp_path):
    samples = classifier_samples(tmp_path)[:-1]
    with pytest.raises(ValueError, match='同時出現在訓練集與驗證集'):
        prepare_dataset('classifier', samples, tmp_path / 'dataset', {'size': 64})


@pytest.mark.parametrize('leak', ['content', 'group'])
def test_exact_content_or_group_cannot_leak_into_validation(tmp_path, leak):
    samples = classifier_samples(tmp_path)
    if leak == 'content':
        samples[2]['image_path'] = samples[0]['image_path']
    else:
        samples[0]['group_id'] = samples[2]['group_id'] = 'same-part'
    with pytest.raises(ValueError, match='資料洩漏'):
        prepare_dataset('classifier', samples, tmp_path / 'dataset', {'size': 64})


def detection_samples(tmp_path):
    box = {'x': .1, 'y': .2, 'w': .4, 'h': .6, 'label': '../scratch: 瑕疵'}
    return [sample(tmp_path, 0, 'train', boxes=[box]),
            sample(tmp_path, 1, 'train', boxes=[]),
            sample(tmp_path, 2, 'validation', boxes=[box]),
            sample(tmp_path, 3, 'validation', boxes=[])]


def test_detector_box_mapping_and_explicit_negative_export(tmp_path):
    data = prepare_dataset('detector', detection_samples(tmp_path), tmp_path / 'dataset', {'size': 64})
    document = json.loads((tmp_path / 'dataset' / 'dataset.yaml').read_text(encoding='utf-8'))
    assert document['names'] == ['../scratch: 瑕疵']
    assert 'test' not in document and 'download' not in document
    text = (tmp_path / 'dataset' / 'labels' / 'train' / 'sample_00000000.txt').read_text()
    assert [float(x) for x in text.split()] == pytest.approx([0, .3, .5, .4, .6])
    assert (tmp_path / 'dataset' / 'labels' / 'train' / 'sample_00000001.txt').read_text() == ''
    assert data['counts']['per_class']['../scratch: 瑕疵'] == {'train': 1, 'validation': 1}


def test_unreviewed_empty_boxes_are_not_negative_samples(tmp_path):
    samples = detection_samples(tmp_path)
    samples[1]['annotation']['detection_reviewed'] = False
    with pytest.raises(ValueError, match='未審核空框不是負樣本'):
        prepare_dataset('detector', samples, tmp_path / 'dataset', {'size': 64})


@pytest.mark.parametrize('change', [{'x': -.01}, {'w': 0}, {'h': float('nan')}, {'x': .9}, {'label': ''}])
def test_invalid_roi_boxes_fail_before_dataset_is_written(tmp_path, change):
    samples = detection_samples(tmp_path)
    samples[0]['annotation']['boxes'][0].update(change)
    output = tmp_path / 'dataset'
    with pytest.raises(ValueError):
        prepare_dataset('detector', samples, output, {'size': 64})
    assert not output.exists()


def test_existing_export_cannot_mix_old_and_new_samples(tmp_path):
    output = tmp_path / 'dataset'
    output.mkdir()
    (output / 'old.txt').write_text('keep')
    with pytest.raises(ValueError, match='必須為空'):
        prepare_dataset('classifier', classifier_samples(tmp_path), output, {'size': 64})
    assert (output / 'old.txt').read_text() == 'keep'
