"""Preview geometry stays aligned with the full camera frame."""
import cv2
import numpy as np

from backend.realtime import _overlay


def preview(nodes):
    original = np.zeros((200, 300, 3), dtype=np.uint8)
    encoded = _overlay(original, {'objects': []}, {'nodes': nodes})
    assert not original.any(), 'display annotations must not alter inference input'
    return cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)


def test_preview_draws_roi_at_original_frame_coordinates():
    shown = preview([{'data': {'kind': 'detection_roi', 'params': {
        'roi': {'x': .2, 'y': .25, 'w': .6, 'h': .5}}}}])
    assert shown.shape == (200, 300, 3)
    # The ROI border is x=60..239, y=50..149 in the unchanged camera frame.
    assert shown[80:120, 59:62].max() > 100
    assert shown[80:120, 238:241].max() > 100
    assert shown[48:52, 100:200].max() > 100
    assert shown[148:152, 100:200].max() > 100
    assert shown[80:120, 20:35].max() < 30
    assert shown[80:120, 270:285].max() < 30


def test_contact_line_uses_saved_defaults_and_shows_only_finite_segment():
    shown = preview([{'data': {'kind': 'custom_logic', 'params': {},
        'definition_snapshot': {'params_schema': {'type': 'object', 'properties': {
            'line': {'type': 'object', 'format': 'line',
                     'default': {'x1': .5, 'y1': .2, 'x2': .5, 'y2': .8}}}}}}}])
    assert shown[60:140, 149:152].max() > 100
    assert shown[15:25, 148:153].max() < 30
    assert shown[180:190, 148:153].max() < 30
    # A contact line has no directional arrowhead outside its geometric segment.
    assert shown[149:157, 139:146].max() < 30
    assert shown[149:157, 155:162].max() < 30


def test_legacy_crossing_line_retains_direction_arrow():
    shown = preview([{'data': {'kind': 'custom_logic', 'params': {},
        'definition_snapshot': {'params_schema': {'type': 'object', 'properties': {
            'direction': {'type': 'string', 'default': 'both'},
            'line': {'type': 'object', 'format': 'line',
                     'default': {'x1': .5, 'y1': .2, 'x2': .5, 'y2': .8}}}}}}}])
    assert shown[149:157, 139:146].max() > 100
    assert shown[149:157, 155:162].max() > 100
