"""Check Agent schema diagnostics, bounded repair, and real sandbox outputs."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    with tempfile.TemporaryDirectory(prefix='inspectflow-agent-schema-') as temporary:
        os.environ['INSPECTFLOW_DATA'] = temporary
        from fastapi.testclient import TestClient
        from backend import main as api
        from backend import agent_provider, custom_node_agent

        payload = {'frame': {'frame_id': 1, 'timestamp': 0, 'run_epoch': 'schema-check',
                             'width': 100, 'height': 100},
                   'objects': [{'observed': True}, {'observed': False}, {'observed': True}],
                   'events': [], 'outputs': {}, 'metrics': {}}
        definition = {
            'name': 'Visible objects', 'description': 'Count only current observed objects',
            'purpose': 'generic', 'requirements': {'requires': [], 'provides': []},
            'code': 'def run(payload, state, params):\n'
                    '    count = sum(obj.get("observed") is True for obj in payload["objects"])\n'
                    '    return {"outputs": {}, "state": {}, "events": [], "metrics": {"visible_count": count}}\n',
            'params_schema': {'type': 'object', 'properties': {}},
            'output_schema': {'type': 'object', 'properties': {'visible_count': {'type': 'integer'}},
                              'required': ['visible_count']},
            'initial_state': {},
            'tests': [{'payload': payload, 'expected': {'outputs': {}, 'metrics': {'visible_count': 2}}}],
        }
        results = []

        def check(name, action):
            try:
                action()
            except Exception as exc:
                results.append({'check': name, 'passed': False, 'error': str(exc)})
            else:
                results.append({'check': name, 'passed': True})

        def diagnose():
            result = custom_node_agent.preflight_definition(definition)
            assert not result['passed'], 'Contradictory output_schema accepted'
            problem = next(row for row in result['diagnostics'] if row['code'] == 'output_schema_mismatch')
            assert all(word in problem['message'] for word in ('output_schema', 'outputs', 'metrics'))

        def permit_valid_schema():
            valid = copy.deepcopy(definition)
            valid['output_schema'] = {'type': 'object', 'properties': {}, 'additionalProperties': False}
            assert custom_node_agent.preflight_definition(valid)['passed']
            # A separate output with the same name as a metric is also valid.
            valid['output_schema'] = definition['output_schema']
            valid['tests'][0]['expected']['outputs'] = {'visible_count': 2}
            assert custom_node_agent.preflight_definition(valid)['passed']

        check('diagnose metric mistakenly required in output_schema', diagnose)
        check('permit metrics-only schema and separately declared outputs', permit_valid_schema)
        with TestClient(api.app) as client:
            pid = client.post('/api/projects', json={'name': 'Schema regression'}).json()['id']
            session = agent_provider._ProviderSession(str(api.ROOT.resolve()), 'gemini', 'controlled-response', 'unused')

            def controlled_route(repair):
                contexts = []

                def complete(root, system, prompt, images, **kwargs):
                    context = json.loads(prompt)
                    contexts.append(context)
                    draft = copy.deepcopy(definition)
                    if repair and context.get('repair'):
                        draft['output_schema'] = {'type': 'object', 'properties': {}, 'additionalProperties': False}
                    return {'text': json.dumps({'explanation': 'Count current observed objects', 'questions': [],
                                                'definitions': [draft]}), 'provider': 'gemini', 'model': 'controlled-response'}

                with patch.object(agent_provider, 'prepare_session', return_value=session), \
                        patch.object(agent_provider, 'complete', complete):
                    response = client.post(f'/api/projects/{pid}/custom-node-agent',
                                           json={'prompt': 'Count observed objects into metrics.visible_count; outputs empty.'})
                assert response.status_code == 200, response.text
                body = response.json()
                expected_attempts = 2 if repair else 3
                assert len(body['attempts']) == expected_attempts, body['attempts']
                assert body['passed'] is repair, body['error']
                assert len(contexts) == expected_attempts
                assert any(item['code'] == 'output_schema_mismatch'
                           for item in contexts[1]['repair']['diagnostics']), contexts[1]['repair']
                if repair:
                    actual = body['tests'][0]['results'][0]['result']
                    assert actual['metrics'] == {'visible_count': 2} and actual['outputs'] == {}, actual

            check('repair schema using diagnostics and preserve requested real sandbox metric', lambda: controlled_route(True))
            check('stop after three invalid drafts with actionable diagnostics', lambda: controlled_route(False))
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0 if all(row['passed'] for row in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
