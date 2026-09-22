"""Reject false-positive validation reports; fixtures are not accuracy evidence."""

import copy

import pytest

from scripts.validate_application_e2e import check_classification, check_counts


def flow(line=None):
    return {'nodes': [{'id': 'count', 'data': {
        'params': {}, 'definition_snapshot': {'params_schema': {
            'type': 'object', 'properties': {
                'line': {'type': 'object', 'format': 'line', 'default': line or
                         {'x1': .5, 'y1': 0., 'x2': .5, 'y2': 1.}},
                'line_id': {'type': 'string', 'default': 'demo-line'}},
            'required': ['line', 'line_id']}}}}]}


def frame(index, bbox=None, total=0, events=None):
    obj = {'bbox': bbox or [0, 10, 4, 20], 'track_id': 'product-1',
           'observed': True, 'label': 'apple', 'classification': {'label': 'apple'}}
    return {'frame': {'frame_id': index, 'run_epoch': 'run-1', 'width': 100, 'height': 100},
            'objects': [obj], 'metrics': {'count': {'total': total,
                         'by_class': {'apple': total} if total else {}}},
            'events': events or []}


def contact_event():
    return {'node_id': 'count', 'type': 'line_contact', 'run_epoch': 'run-1',
            'track_id': 'product-1', 'line_id': 'demo-line', 'frame_id': 1, 'label': 'apple'}


def test_contact_oracle_counts_first_bbox_touch_before_center_crossing():
    # The rectangle touches x=50 while its centre is still x=47.5.
    frames = [frame(0), frame(1, [45, 10, 50, 20], 1, [contact_event()]),
              frame(2, [40, 10, 55, 20], 1), frame(3, [0, 10, 4, 20], 1),
              frame(4, [45, 10, 50, 20], 1)]
    assert check_counts(frames, 'count', 1, {'apple': 1}, flow=flow())['total'] == 1


def test_contact_oracle_rejects_fixed_final_total_from_first_frame():
    with pytest.raises(AssertionError, match='actual bbox contact'):
        check_counts([frame(0, total=3)], 'count', 3, flow=flow())


def test_contact_oracle_rejects_delayed_center_crossing_count():
    with pytest.raises(AssertionError, match='actual bbox contact'):
        check_counts([frame(0), frame(1, [45, 10, 50, 20])], 'count', 0, flow=flow())


def test_contact_oracle_requires_matching_contact_events():
    with pytest.raises(AssertionError, match='missing or extra contact events'):
        check_counts([frame(0), frame(1, [45, 10, 50, 20], 1)], 'count', 1, flow=flow())
    event = contact_event()
    event['track_id'] = 'unrelated-product'
    with pytest.raises(AssertionError, match='event does not match'):
        check_counts([frame(0), frame(1, [45, 10, 50, 20], 1, [event])], 'count', 1, flow=flow())


def test_contact_oracle_excludes_finite_line_extension():
    line = {'x1': .5, 'y1': 0., 'x2': .5, 'y2': .4}
    assert check_counts([frame(0), frame(1, [45, 60, 55, 70])],
                        'count', 0, {}, flow=flow(line))['total'] == 0


def truths():
    return [[{'class_name': label, 'bbox': [0, index * 30, 20, index * 30 + 20]}
             for index, label in enumerate(('apple', 'banana', 'orange'))]]


def classified_frame():
    result = frame(0)
    result['objects'] = [{'bbox': item['bbox'], 'classification': {'label': item['class_name']}}
                         for item in truths()[0]]
    return result


def test_classification_requires_all_three_truth_objects_per_frame():
    sample = classified_frame()
    sample['objects'] = sample['objects'][:1]
    report = check_classification([sample], truths())
    assert report['accuracy_on_observed_objects'] == 1
    assert report['missed_observations'] == 2
    assert report['accuracy_including_missed_objects'] == 1 / 3
    assert report['passed'] is False


def test_classification_rejects_duplicate_and_unrelated_detections():
    for bbox in ([0, 0, 20, 20], [80, 80, 90, 90]):
        sample = classified_frame()
        extra = copy.deepcopy(sample['objects'][0])
        extra['bbox'] = bbox
        sample['objects'].append(extra)
        report = check_classification([sample], truths())
        assert report['extra_observations'] == 1
        assert report['passed'] is False


def test_classification_accepts_exact_truth_and_rejects_wrong_class():
    sample = classified_frame()
    report = check_classification([sample], truths())
    assert report['passed'] is True
    assert report['observed_by_class'] == {'apple': 1, 'banana': 1, 'orange': 1}
    sample['objects'][1]['classification']['label'] = 'orange'
    assert check_classification([sample], truths())['passed'] is False
