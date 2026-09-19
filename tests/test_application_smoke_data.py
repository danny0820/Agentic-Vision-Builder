"""Fixture preparation preserves source provenance and rejects unsafe downloads."""
import io
import cv2
import numpy as np
import pytest

from scripts.prepare_application_smoke_data import (bounded_download, select_spread,
                                                    validate_relative_path, compose_fruit_sequence,
                                                    prepare_detector_crops)


def test_selection_spreads_across_source_rotation_and_is_deterministic():
    files = [{'name': f'{index}_100.jpg'} for index in range(100)]
    selected = select_spread(files, 5)
    assert [item['name'] for item in selected] == ['0_100.jpg', '25_100.jpg', '50_100.jpg', '74_100.jpg', '99_100.jpg']
    with pytest.raises(ValueError, match='not enough'):
        select_spread(files[:2], 3)


@pytest.mark.parametrize('value', ['../escape.jpg', '/absolute.jpg', 'folder/../../escape.jpg', 'x\\escape.jpg', 'https://example.com/a.jpg'])
def test_download_destination_cannot_escape_fixture_root(value):
    with pytest.raises(ValueError):
        validate_relative_path(value)


def test_bounded_download_does_not_leave_oversized_partial_file(tmp_path):
    class Response(io.BytesIO):
        headers = {}

        def geturl(self):
            return 'https://raw.githubusercontent.com/fruits-360/example/file.jpg'

    def opener(request, timeout):
        return Response(b'x' * 100)

    destination = tmp_path / 'image.jpg'
    with pytest.raises(ValueError, match='limit'):
        bounded_download('https://raw.githubusercontent.com/fruits-360/example/file.jpg', destination,
                         max_bytes=20, opener=opener)
    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []


def test_composed_sequence_records_real_source_lineage_and_expected_crossings(tmp_path):
    sources = []
    for index, label in enumerate(('apple', 'banana', 'orange')):
        image = np.full((100, 100, 3), (30+index*60, 50, 80), dtype=np.uint8)
        path = tmp_path / f'{label}.jpg'
        cv2.imwrite(str(path), image)
        sources.append({'id': label, 'path': path.name, 'class_name': label, 'split': 'test'})
    result = compose_fruit_sequence(tmp_path, sources)
    assert result['kind'] == 'composed_sequence_from_real_photos'
    assert result['source_ids'] == ['apple', 'banana', 'orange']
    assert result['expected_crossings'] == {'apple': 1, 'banana': 1, 'orange': 1, 'total': 3}
    assert result['frame_count'] == 36
    assert len(result['objects'][0]) == 3
    for first, last in zip(result['objects'][0], result['objects'][-1]):
        assert first['object_id'] == last['object_id']
        assert first['bbox'][0] < 320 < last['bbox'][0]
    capture = cv2.VideoCapture(str(tmp_path / result['video_path']))
    decoded = 0
    try:
        while capture.read()[0]:
            decoded += 1
    finally:
        capture.release()
    assert decoded == 36


def test_detector_crops_exclude_missing_target_and_preserve_actual_box(tmp_path, monkeypatch):
    from backend import supervised
    sources = []
    for label in ('apple', 'banana', 'orange'):
        path = tmp_path / f'{label}.jpg'
        cv2.imwrite(str(path), np.full((100, 100, 3), (50, 80, 100), dtype=np.uint8))
        sources.append({'id': label, 'path': path.name, 'class_name': label, 'split': 'train', 'group_id': label})
    weights = tmp_path / 'weights.pt'
    weights.write_bytes(b'trusted model boundary test')
    monkeypatch.setattr(supervised, 'load_model', lambda *args: object())
    monkeypatch.setattr(supervised, 'predict', lambda *args, **kwargs: {'detections': [
        {'name': 'apple', 'bbox': [242.5, 36.5, 399.2, 190.2], 'confidence': .9},
        {'name': 'banana', 'bbox': [250, 260, 390, 330], 'confidence': .2},
        {'name': 'donut', 'bbox': [240, 425, 400, 585], 'confidence': .95}]})
    manifest = {'images': sources}
    result = prepare_detector_crops(tmp_path, manifest, weights)
    assert result['available'] == {'train': {'apple': 1, 'banana': 0, 'orange': 0},
                                    'validation': {'apple': 0, 'banana': 0, 'orange': 0},
                                    'test': {'apple': 0, 'banana': 0, 'orange': 0}}
    assert sources[0]['classifier_detection']['bbox'] == [242, 36, 400, 191]
    assert cv2.imread(str(tmp_path / sources[0]['classifier_path'])).shape == (155, 158, 3)
    assert sources[1]['classifier_unavailable'] == 'no_target_detection_at_confidence_0.4'
    assert sources[2]['classifier_unavailable'] == 'no_target_detection_at_confidence_0.4'
    assert 'classifier_path' not in sources[1] and 'classifier_path' not in sources[2]
