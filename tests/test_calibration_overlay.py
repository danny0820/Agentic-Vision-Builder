import cv2
import numpy as np
from types import SimpleNamespace

from backend.vision import render


def test_calibration_overlay_hides_boxes_without_changing_decision():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    score = np.zeros((20, 20), dtype=np.float32)
    score[5:15, 5:15] = 1
    expected, boxed, _ = render(score, image, 0.5, 2, draw_regions=True)
    result, overlay, heat = render(score, image, 0.5, 2)
    assert result == expected
    assert result['regions']
    np.testing.assert_array_equal(overlay, cv2.addWeighted(image, .6, heat, .4, 0))
    assert not np.array_equal(boxed, overlay)


def test_existing_patchcore_result_overlay_is_rebuilt_without_boxes(tmp_path, monkeypatch):
    from backend import lifecycle

    directory = tmp_path / 'job'
    directory.mkdir()
    crop = np.full((20, 20, 3), 40, dtype=np.uint8)
    heat = np.full((20, 20, 3), 120, dtype=np.uint8)
    old_overlay = np.zeros_like(crop)
    cv2.rectangle(old_overlay, (2, 2), (15, 15), (0, 70, 255), 2)
    for name, value in [('crop', crop), ('heat', heat), ('overlay', old_overlay)]:
        cv2.imwrite(str(directory / f'image_{name}.png'), value)
    monkeypatch.setattr(lifecycle, 'api', SimpleNamespace(
        get_job=lambda jid: {'method': 'patchcore', 'project_id': 'project',
                             'results': [{'image_id': 'image'}]},
        project_dir=lambda pid: tmp_path,
    ))
    response = lifecycle.output_image('job', 'image', 'overlay')
    actual = cv2.imdecode(np.frombuffer(response.body, dtype=np.uint8), cv2.IMREAD_COLOR)
    np.testing.assert_array_equal(actual, cv2.addWeighted(crop, .6, heat, .4, 0))
    np.testing.assert_array_equal(cv2.imread(str(directory / 'image_overlay.png')), old_overlay)
