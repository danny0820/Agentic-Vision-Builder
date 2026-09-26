"""Bounded chat contracts; no provider request and no inference side effects."""
import json
from pathlib import Path
import sys

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import workflow_agent


def main():
    action = {'operation': 'run_images', 'version_id': 'version-a', 'image_ids': ['image-a']}
    reply = workflow_agent.decode_chat(json.dumps({'message': '請確認測試來源。', 'action_proposal': action}), 'auto')
    assert reply.action_proposal.operation == 'run_images'
    clarified = workflow_agent.decode_chat(json.dumps({'message': '請選影片。', 'action_proposal': action,
        'questions': [{'id': 'video', 'question': '要用哪支影片？', 'options': ['影片 A', '影片 B']}]}), 'auto')
    assert clarified.action_proposal is None and clarified.questions
    for invalid in ({**action, 'command': 'echo unsafe'}, {'operation': 'train'},
                    {**action, 'project_id': 'other-project'}):
        try:
            workflow_agent.decode_chat(json.dumps({'message': 'test', 'action_proposal': invalid}), 'auto')
        except ValidationError:
            pass
        else:
            raise AssertionError('unbounded action accepted')
    explained = workflow_agent.ResultExplanation.model_validate({
        'explanation': [{'text': '標註不足，尚無法判断準確度。', 'evidence_ids': ['coverage']},
                        {'text': '準確率為 99%。', 'evidence_ids': ['coverage']},
                        {'text': '資料品質完美。', 'evidence_ids': ['invented']}],
        'hypotheses': [], 'next_steps': []})
    safe = workflow_agent.verified_explanation(explained, {'evidence': [{'id': 'coverage'}]})
    assert len(safe['explanation']) == 1 and '不足' in safe['explanation'][0]['text']
    assert workflow_agent.verified_explanation(explained, None) is None
    print(json.dumps({'passed': True, 'checks': ['action decoding', 'clarification wins',
        'unknown/extra action rejection', 'evidence and numerical narrative filter']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
