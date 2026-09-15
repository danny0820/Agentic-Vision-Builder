import pytest

from backend.contracts import Node, NodeData
from backend.vision import apply_quality
from backend.evaluation import summarize


@pytest.mark.parametrize(('threshold', 'accepted'), [(.5, True), (.8, False)])
def test_confidence_threshold_works_without_quality_decisions(threshold, accepted):
    node = Node(id='decision', data=NodeData(kind='classification_decision',
                                           confidence=threshold, decision_enabled=False))
    raw = {'classes': [{'name': 'cat', 'confidence': .7}, {'name': 'dog', 'confidence': .3}]}
    result = apply_quality(raw, node)
    assert result['confidence_passed'] is accepted
    assert result['decision'] == 'UNSCORED'
    assert result['predicted_class'] == 'cat'
    assert result['classes'] == raw['classes']


def test_rejected_classifications_are_not_counted_as_accepted_predictions():
    summary = summarize([
        {'actual_class': 'cat', 'predicted_class': 'cat', 'confidence_passed': False, 'decision': 'UNSCORED'},
        {'actual_class': 'dog', 'predicted_class': 'dog', 'confidence_passed': True, 'decision': 'UNSCORED'},
    ], 'classifier')['metrics']['classification']
    assert summary['evaluated'] == 1
    assert summary['unavailable'] == 1
