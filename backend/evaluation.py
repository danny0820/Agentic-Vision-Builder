"""Inspectable quality, classification and detection metrics without model access.

Detector AP uses classwise confidence ordering, one-to-one greedy IoU matching
and 101-point interpolated AP. It evaluates the stored pipeline outputs, which
may already have confidence/class filters; it is not a COCO benchmark evaluator.
"""

from collections import Counter, defaultdict
import math


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _failed(row):
    return bool(row.get('error')) or row.get('status') in ('failed', 'cancelled') or row.get('decision') in ('ERROR', 'FAILED')


def _decision(row):
    return row.get('decision') or row.get('predicted') or row.get('result') or row.get('status')


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def image_auroc(labels, scores):
    """Mann-Whitney AUROC; tied score pairs contribute one half."""
    if len(labels) != len(scores):
        raise ValueError('AUROC 標註與分數數量不同')
    pairs = []
    for label, score in zip(labels, scores):
        value = _number(score)
        if label not in (0, 1) or value is None:
            raise ValueError('AUROC 需要有限分數與二元標註')
        pairs.append((value, label))
    positive = sum(label for _, label in pairs)
    negative = len(pairs) - positive
    if not positive or not negative:
        return None
    pairs.sort(key=lambda item: item[0])
    rank_sum, start = 0., 0
    while start < len(pairs):
        end = start + 1
        while end < len(pairs) and pairs[end][0] == pairs[start][0]:
            end += 1
        rank = (start + 1 + end) / 2
        rank_sum += rank * sum(label for _, label in pairs[start:end])
        start = end
    return (rank_sum - positive * (positive + 1) / 2) / (positive * negative)


def _classification(rows):
    labeled = [row for row in rows if isinstance(row.get('actual_class'), str) and row['actual_class'].strip()]
    if not labeled:
        return None
    confusion = defaultdict(Counter)
    total_support = Counter(row['actual_class'] for row in labeled)
    abstained = 0
    for row in labeled:
        predicted = row.get('predicted_class')
        if _failed(row) or row.get('confidence_passed') is False or not isinstance(predicted, str) or not predicted.strip():
            abstained += 1
            continue
        confusion[row['actual_class']][predicted] += 1
    labels = sorted(set(total_support) | {key for values in confusion.values() for key in values})
    evaluated = sum(sum(values.values()) for values in confusion.values())
    correct = sum(confusion[name][name] for name in labels)
    per_class = {}
    for name in labels:
        true_positive = confusion[name][name]
        actual_count = sum(confusion[name].values())
        predicted_count = sum(values[name] for values in confusion.values())
        per_class[name] = {
            'support': total_support[name], 'evaluated_support': actual_count,
            'true_positive': true_positive, 'false_negative': actual_count - true_positive,
            'false_positive': predicted_count - true_positive,
            'precision': _ratio(true_positive, predicted_count),
            'recall': _ratio(true_positive, actual_count),
        }
    return {
        'labeled': len(labeled), 'evaluated': evaluated, 'unavailable': abstained,
        'coverage': _ratio(evaluated, len(labeled)), 'accuracy': _ratio(correct, evaluated),
        'labels': labels, 'confusion': {name: {other: confusion[name][other] for other in labels} for name in labels},
        'per_class': per_class, 'prediction_basis': 'raw_top1_class_independent_of_quality_rule',
    }


def _box(value, prediction=False):
    if not isinstance(value, dict):
        return None
    coords = value.get('original_bbox') if prediction else value.get('bbox')
    if coords is None and not prediction:
        coords = value.get('original_bbox')
    # Predictions must explicitly carry original coordinates. Never compare ROI
    # or model coordinates with the original-image ground truth by accident.
    if not isinstance(coords, (list, tuple)) or len(coords) != 4:
        return None
    coordinates = [_number(item) for item in coords]
    if any(item is None for item in coordinates):
        return None
    x1, y1, x2, y2 = coordinates
    if min(x1, y1) < 0 or x2 <= x1 or y2 <= y1:
        return None
    name = value.get('name') if prediction else value.get('label', value.get('name'))
    if not isinstance(name, str) or not name.strip():
        return None
    confidence = _number(value.get('confidence')) if prediction else 1.
    if confidence is None or not 0 <= confidence <= 1:
        return None
    return {'bbox': coordinates, 'name': name, 'confidence': confidence}


def intersection_over_union(first, second):
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0., right - left) * max(0., bottom - top)
    union = (first[2] - first[0]) * (first[3] - first[1]) + (second[2] - second[0]) * (second[3] - second[1]) - intersection
    return intersection / union if union > 0 else 0.


def _class_detection(truth, predictions, threshold):
    support = sum(len(boxes) for boxes in truth.values())
    matched = defaultdict(set)
    tp = fp = 0
    curve = []
    # Python stable sort defines reproducible equal-confidence ordering.
    for image_id, prediction in sorted(predictions, key=lambda item: -item[1]['confidence']):
        target_index, target_overlap = None, threshold
        for index, target in enumerate(truth.get(image_id, [])):
            if index in matched[image_id]:
                continue
            overlap = intersection_over_union(target['bbox'], prediction['bbox'])
            if overlap >= target_overlap and (target_index is None or overlap > target_overlap):
                target_index, target_overlap = index, overlap
        if target_index is None:
            fp += 1
        else:
            tp += 1
            matched[image_id].add(target_index)
        curve.append((_ratio(tp, support) or 0., tp / (tp + fp)))
    ap = None
    if support:
        ap = sum(max((precision for recall, precision in curve if recall + 1e-12 >= point / 100), default=0.)
                 for point in range(101)) / 101
    return {'support': support, 'predictions': len(predictions), 'true_positive': tp,
            'false_positive': fp, 'false_negative': support - tp,
            'precision': _ratio(tp, tp + fp), 'recall': _ratio(tp, support), 'ap': ap}


def _detection(rows):
    reviewed = [row for row in rows if row.get('detection_reviewed') is True]
    if not reviewed:
        return None
    truth_by_class = defaultdict(lambda: defaultdict(list))
    predictions_by_class = defaultdict(list)
    evaluated = invalid = failed = 0
    for image_id, row in enumerate(reviewed):
        if _failed(row):
            failed += 1
            continue
        actual = row.get('actual_boxes')
        predictions = row.get('detections')
        if not isinstance(actual, list) or not isinstance(predictions, list):
            invalid += 1
            continue
        boxes = [_box(value) for value in actual]
        predicted_boxes = [_box(value, prediction=True) for value in predictions]
        if any(value is None for value in boxes + predicted_boxes):
            invalid += 1
            continue
        evaluated += 1
        for box in boxes:
            truth_by_class[box['name']][image_id].append(box)
        for box in predicted_boxes:
            predictions_by_class[box['name']].append((image_id, box))
    names = sorted(set(truth_by_class) | set(predictions_by_class))
    thresholds = [round(.5 + step * .05, 2) for step in range(10)]
    per_class, all_ap50, all_ap = {}, [], []
    for name in names:
        results = [_class_detection(truth_by_class[name], predictions_by_class[name], threshold) for threshold in thresholds]
        aps = [result['ap'] for result in results if result['ap'] is not None]
        per_class[name] = {**{key: value for key, value in results[0].items() if key != 'ap'},
                           'ap50': results[0]['ap'], 'ap50_95': sum(aps) / len(aps) if aps else None,
                           'ap_by_iou': {f'{threshold:.2f}': result['ap'] for threshold, result in zip(thresholds, results)}}
        if aps:
            all_ap50.append(results[0]['ap'])
            all_ap.extend(aps)
    tp = sum(result['true_positive'] for result in per_class.values())
    fp = sum(result['false_positive'] for result in per_class.values())
    fn = sum(result['false_negative'] for result in per_class.values())
    return {
        'reviewed_images': len(reviewed), 'evaluated_images': evaluated, 'failed_images': failed,
        'invalid_or_missing_outputs': invalid, 'coverage': _ratio(evaluated, len(reviewed)),
        'true_positive': tp, 'false_positive': fp, 'false_negative': fn,
        'precision': _ratio(tp, tp + fp), 'recall': _ratio(tp, tp + fn),
        'map50': sum(all_ap50) / len(all_ap50) if all_ap50 else None,
        'map50_95': sum(all_ap) / len(all_ap) if all_ap else None,
        'per_class': per_class, 'iou_thresholds': thresholds,
        'protocol': 'classwise_greedy_iou_101point_v1', 'scope': 'stored_pipeline_predictions',
        'confidence_tie_break': 'stable_result_and_prediction_order',
        'coordinate_space': 'original_image_pixels_xyxy',
    }


def summarize(results, method):
    """Summarize every input record, with explicit metric coverage/denominators.

    ``actual`` is independent OK/NG quality truth. ``actual_class`` is the
    explicit class annotation. Reviewed detector truth uses ``actual_boxes``
    with {bbox: [x1,y1,x2,y2], label}; predictions must have original_bbox.
    """
    counts = dict.fromkeys(('normal', 'defect', 'false_positive', 'missed', 'unknown',
                           'unscored', 'unlabeled', 'failed', 'total', 'evaluated',
                           'evaluated_normal', 'evaluated_defect', 'predicted_normal', 'predicted_defect'), 0)
    confusion = {'true_negative': 0, 'false_positive': 0, 'false_negative': 0, 'true_positive': 0}
    labels, scores = [], []
    for row in results:
        counts['total'] += 1
        actual = row.get('actual')
        if actual == 'OK':
            counts['normal'] += 1
        elif actual == 'NG':
            counts['defect'] += 1
        else:
            counts['unlabeled'] += 1
        if _failed(row):
            counts['failed'] += 1
            continue
        decision = _decision(row)
        if decision == 'OK':
            counts['predicted_normal'] += 1
        elif decision == 'NG':
            counts['predicted_defect'] += 1
        elif decision == 'UNSCORED':
            counts['unscored'] += 1
        else:
            counts['unknown'] += 1
        if actual in ('OK', 'NG'):
            score = _number(row.get('image_score', row.get('score')))
            if score is not None:
                labels.append(int(actual == 'NG'))
                scores.append(score)
        if actual not in ('OK', 'NG') or decision not in ('OK', 'NG'):
            continue
        counts['evaluated'] += 1
        counts['evaluated_normal' if actual == 'OK' else 'evaluated_defect'] += 1
        key = ('true_negative' if decision == 'OK' else 'false_positive') if actual == 'OK' else ('false_negative' if decision == 'OK' else 'true_positive')
        confusion[key] += 1
    tn, fp, fn, tp = (confusion[key] for key in ('true_negative', 'false_positive', 'false_negative', 'true_positive'))
    counts.update(false_positive=fp, missed=fn)
    labeled = counts['normal'] + counts['defect']
    metrics = {
        'confusion': confusion, 'accuracy': _ratio(tp + tn, counts['evaluated']),
        'precision': _ratio(tp, tp + fp), 'recall': _ratio(tp, tp + fn),
        'false_positive_rate': _ratio(fp, tn + fp), 'false_negative_rate': _ratio(fn, tp + fn),
        'evaluated': counts['evaluated'], 'labeled': labeled,
        'coverage': _ratio(counts['evaluated'], labeled),
        'image_auroc': image_auroc(labels, scores), 'auroc_evaluated': len(scores),
        'classification': _classification(results) if method == 'classifier' else None,
        'detection': _detection(results) if method == 'detector' else None,
    }
    return {'counts': counts, 'metrics': metrics}
