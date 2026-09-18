"""Chat answers and validated workflow proposals share a bounded conversation."""
import json

from test_workflow_agent import agent, recipe
from test_lifecycle import api, good, workspace


def chat(client, prompt='分類跟物件偵測有什麼不同？', **fields):
    return client.post('/api/agent/chat', data={'prompt': prompt, **fields})


def test_question_returns_answer_without_creating_plan_or_project(agent):
    client, projects, _, calls, responses = agent
    responses.append({'message': '你可以用分類判斷整張圖片的類別；物件偵測則會標出物件位置。'})
    result = good(chat(client))
    assert result['plan'] is None
    assert result['questions'] == []
    assert '你可以' in result['message']
    assert good(projects.get('/api/projects')) == []
    with api.db() as db:
        assert db.execute('SELECT COUNT(*) FROM agent_plans').fetchone()[0] == 0
    assert '不要為了回答問題而建立' in calls[-1]['system']


def test_chat_can_propose_apply_and_then_explain_without_replacing_plan(agent):
    client, projects, _, calls, responses = agent
    responses.append({'message': '分類會判斷整張圖片。'})
    first = good(chat(client))
    responses.append({'message': '我先替你建立不擴增的分類流程。', 'recipe': recipe('classifier')})
    second = good(chat(client, '請建立分類流程', previous_turn_id=first['id']))
    assert second['plan']['method'] == 'classifier'
    assert second['questions']
    assert good(projects.get('/api/projects')) == []
    responses.append({'message': '你的資料擴增尚未啟用，因為還需要確認方向與顏色是否影響判定。'})
    third = good(chat(client, '為什麼沒用擴增？', previous_turn_id=second['id']))
    assert third['plan'] is None
    context = json.loads(calls[-1]['prompt'])
    assert context['conversation'][0]['assistant'] == first['message']
    assert context['conversation'][1]['description'] == '請建立分類流程'
    assert context['previous_validated_recipe']['method'] == 'classifier'
    applied = good(client.post(f'/api/agent/plans/{second["plan"]["id"]}/apply', json={'name': '聊天建立'}))
    assert applied['method'] == 'classifier'


def test_chat_question_answers_are_checked_and_kept_in_context(agent):
    client, _, _, calls, responses = agent
    responses.append({'message': '先請你確認拍攝條件。', 'questions': [
        {'id': 'direction', 'question': '方向會影響你的類別嗎？', 'options': ['會', '不會', '還不確定']}]})
    first = good(chat(client, '我要分類左右零件'))
    assert chat(client, previous_turn_id=first['id'], answers='[{"question_id":"fake","answer":"會"}]').status_code == 422
    responses.append({'message': '既然方向重要，我建議先不做翻轉。'})
    result = good(chat(client, '', previous_turn_id=first['id'], answers=json.dumps([
        {'question_id': 'direction', 'answer': '會'}])))
    assert result['plan'] is None
    context = json.loads(calls[-1]['prompt'])
    assert context['answers'][0]['question'] == '方向會影響你的類別嗎？'
    assert context['answers'][0]['answer'] == '會'


def test_chat_invalid_flow_is_not_saved_and_is_retried(agent):
    client, _, _, calls, responses = agent
    invalid = {'message': '建立流程', 'recipe': recipe('classifier', processing=[{'kind': 'shell'}])}
    responses.extend([invalid, invalid])
    result = chat(client, '建立流程')
    assert result.status_code == 502
    assert len(calls) == 2


def test_chat_continuation_requires_saved_turn_and_respects_requested_method(agent):
    client, _, _, calls, responses = agent
    assert chat(client, previous_turn_id='missing').status_code == 404
    assert not calls
    responses.extend([{'message': '建議流程', 'recipe': recipe('detector')}] * 2)
    assert chat(client, '建立分類流程', method='classifier').status_code == 502


def test_chat_keeps_questions_in_history_without_saving_reference_bytes(agent):
    from test_workflow_agent import image_bytes
    client, _, _, calls, responses = agent
    question = {'id': 'surface', 'question': '你想辨識表面的細小刮傷嗎？',
                'options': ['是', '不是', '還不確定']}
    responses.append({'message': '請確認你的檢測目標。', 'questions': [question]})
    first = good(client.post('/api/agent/chat', files=[('files', ('part.png', image_bytes(), 'image/png'))]))
    assert len(calls[-1]['images']) == 1
    with api.db() as db:
        saved = db.execute('SELECT body FROM agent_turns WHERE id=?', (first['id'],)).fetchone()[0]
    assert calls[-1]['images'][0]['data'] not in saved
    assert client.post(f'/api/agent/plans/{first["id"]}/apply', json={'name': 'not a plan'}).status_code == 404
    responses.append({'message': '我會先保留細節，不使用可能抹去刮傷的處理。'})
    good(chat(client, '是，細小刮傷', previous_turn_id=first['id']))
    context = json.loads(calls[-1]['prompt'])
    assert context['conversation'][0]['questions'] == [question]
    assert calls[-1]['images'] == []
