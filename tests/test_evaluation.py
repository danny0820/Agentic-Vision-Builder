import pytest

from backend.evaluation import image_auroc, intersection_over_union, summarize


def test_quality_metrics_account_for_failures_unknown_and_unlabeled():
    rows = [
        {'actual': 'OK', 'decision': 'OK', 'image_score': .1},
        {'actual': 'OK', 'decision': 'NG', 'image_score': .8},
        {'actual': 'NG', 'decision': 'OK', 'image_score': .4},
        {'actual': 'NG', 'decision': 'NG', 'image_score': .9},
        {'actual': 'NG', 'decision': 'UNKNOWN'},
        {'actual': 'OK', 'decision': 'UNSCORED'},
        {'actual': 'OK', 'status': 'failed', 'error': '模型未就緒'},
        {'actual': 'unknown', 'decision': 'NG'},
    ]
    summary = summarize(rows, 'patchcore')
    counts, metrics = summary['counts'], summary['metrics']
    assert counts['total'] == 8
    assert counts['normal'] == 4 and counts['defect'] == 3
    assert counts['failed'] == counts['unknown'] == counts['unscored'] == counts['unlabeled'] == 1
    assert counts['evaluated'] == 4
    assert counts['false_positive'] == counts['missed'] == 1
    assert metrics['accuracy'] == metrics['precision'] == metrics['recall'] == .5
    assert metrics['false_positive_rate'] == metrics['false_negative_rate'] == .5
    assert metrics['coverage'] == pytest.approx(4 / 7)
    assert metrics['image_auroc'] == .75 and metrics['auroc_evaluated'] == 4


@pytest.mark.parametrize('labels,scores,expected', [
    ([0, 1], [1, 2], 1), ([0, 1], [2, 1], 0), ([0, 1], [1, 1], .5),
    ([0, 0, 1, 1], [1, 2, 2, 3], .875), ([0, 0], [1, 2], None), ([], [], None),
])
def test_auroc_ties_and_class_availability(labels, scores, expected):
    assert image_auroc(labels, scores) == expected


def test_nonfinite_scores_excluded_with_visible_auroc_denominator():
    result = summarize([{'actual': 'OK', 'decision': 'OK', 'image_score': float('nan')},
                        {'actual': 'NG', 'decision': 'NG', 'image_score': 2}], 'patchcore')
    assert result['metrics']['image_auroc'] is None
    assert result['metrics']['auroc_evaluated'] == 1
    assert result['metrics']['accuracy'] == 1


def test_classifier_classes_are_independent_of_ok_ng_quality():
    rows = [{'actual_class': 'scratch', 'predicted_class': 'scratch', 'actual': 'NG', 'decision': 'UNKNOWN'},
            {'actual_class': 'normal', 'predicted_class': 'scratch', 'actual': 'OK', 'decision': 'NG'},
            {'actual_class': 'normal', 'status': 'failed', 'error': 'OOM'},
            {'actual': 'OK', 'predicted_class': 'normal', 'decision': 'OK'}]
    result = summarize(rows, 'classifier')['metrics']['classification']
    assert result['labeled'] == 3 and result['evaluated'] == 2 and result['unavailable'] == 1
    assert result['accuracy'] == .5
    assert result['per_class']['scratch']['recall'] == 1
    assert result['per_class']['scratch']['precision'] == .5
    assert result['per_class']['normal']['support'] == 2
    assert result['per_class']['normal']['evaluated_support'] == 1
    assert result['confusion']['normal']['scratch'] == 1


def detected(*predictions, actual=None, reviewed=True):
    return {'detection_reviewed': reviewed, 'actual_boxes': actual if actual is not None else [{'bbox': [10, 10, 30, 30], 'label': 'scratch'}],
            'detections': list(predictions)}


def prediction(box=None, confidence=.9, name='scratch'):
    return {'original_bbox': box or [10, 10, 30, 30], 'confidence': confidence, 'name': name}


def test_perfect_detection_and_explicit_empty_negative():
    rows = [detected(prediction()), detected(actual=[])]
    result = summarize(rows, 'detector')['metrics']['detection']
    assert result['map50'] == result['map50_95'] == result['precision'] == result['recall'] == 1
    assert result['evaluated_images'] == 2
    assert result['per_class']['scratch']['support'] == 1
    assert result['scope'] == 'stored_pipeline_predictions'


def test_detector_high_confidence_false_positive_reduces_ap_and_duplicate_is_not_tp():
    rows = [detected(prediction([50, 50, 70, 70], .99), prediction(confidence=.9), prediction(confidence=.8))]
    result = summarize(rows, 'detector')['metrics']['detection']
    assert result['true_positive'] == 1 and result['false_positive'] == 2
    assert result['precision'] == pytest.approx(1 / 3)
    assert result['map50'] == .5 and result['map50_95'] == .5


def test_detector_iou_thresholds_use_actual_geometry():
    assert intersection_over_union([0, 0, 10, 10], [0, 0, 10, 5]) == .5
    rows = [detected(prediction([10, 10, 30, 20]))]
    result = summarize(rows, 'detector')['metrics']['detection']
    assert result['map50'] == 1
    assert result['map50_95'] == .1


def test_detector_requires_reviewed_truth_and_original_coordinates():
    assert summarize([detected(prediction(), reviewed=False)], 'detector')['metrics']['detection'] is None
    wrong_coordinates = {'bbox': [10, 10, 30, 30], 'name': 'scratch', 'confidence': .9}
    rows = [detected(wrong_coordinates), {'detection_reviewed': True, 'error': 'OOM'}]
    result = summarize(rows, 'detector')['metrics']['detection']
    assert result['evaluated_images'] == 0 and result['coverage'] == 0
    assert result['invalid_or_missing_outputs'] == result['failed_images'] == 1
    assert result['map50'] is None and result['map50_95'] is None


def test_detector_wrong_class_is_fp_and_original_class_is_missed():
    result = summarize([detected(prediction(name='normal'))], 'detector')['metrics']['detection']
    assert result['true_positive'] == 0 and result['false_positive'] == result['false_negative'] == 1
    assert result['map50'] == 0
    assert result['per_class']['normal']['ap50'] is None
    assert result['per_class']['scratch']['ap50'] == 0


def test_no_truth_is_not_perfect_accuracy():
    result = summarize([{'decision': 'OK'}], 'classifier')
    assert result['counts']['total'] == result['counts']['unlabeled'] == 1
    assert result['metrics']['accuracy'] is None
    assert result['metrics']['classification'] is None
