import importlib.util
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient


def test_provider_module_is_available():
    assert importlib.util.find_spec('backend.agent_provider') is not None


@pytest.fixture
def provider(tmp_path, monkeypatch):
    from backend import agent_provider

    for name in ('OPENAI_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_API_KEY',
                 'OPENAI_MODEL', 'GEMINI_MODEL'):
        monkeypatch.delenv(name, raising=False)
    app = FastAPI()
    api = SimpleNamespace(ROOT=tmp_path)
    agent_provider.register(app, api)
    with TestClient(app) as client:
        yield client, api, agent_provider


def good(response):
    assert response.is_success, response.text
    return response.json()


def configure(client, selected='openai', key='test-openai-secret', **kwargs):
    payload = {'provider': selected, 'model': 'gpt-4.1-mini' if selected == 'openai' else 'gemini-2.5-flash'}
    if key is not None:
        payload['api_key'] = key
    return good(client.put('/api/agent/config', json=payload | kwargs))


def fake_http(monkeypatch, module, handler):
    original = httpx.Client
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(module, '_client', lambda: original(
        transport=transport, follow_redirects=False, timeout=90))


def test_keys_are_private_per_provider_and_root(provider, tmp_path):
    client, api, module = provider
    initial = good(client.get('/api/agent/config'))
    assert initial['provider'] == 'openai' and not initial['configured']
    saved = configure(client)
    assert saved['configured'] and saved['has_api_key']
    assert 'test-openai-secret' not in json.dumps(saved)
    second = configure(client, 'gemini', None)
    assert not second['has_api_key'] and not second['configured']
    configure(client, 'gemini', 'test-gemini-secret')
    restored = configure(client, 'openai', None)
    assert restored['configured']
    assert not module.get_config(tmp_path / 'another-root')['has_api_key']
    for path in api.ROOT.rglob('*'):
        if path.is_file():
            assert b'test-openai-secret' not in path.read_bytes()
            assert b'test-gemini-secret' not in path.read_bytes()


def test_clear_key_does_not_reuse_other_provider_or_environment(provider, monkeypatch):
    client, _, _ = provider
    monkeypatch.setenv('OPENAI_API_KEY', 'test-environment-secret')
    assert good(client.get('/api/agent/config'))['key_storage'] == 'environment'
    cleared = configure(client, key=None, clear_api_key=True)
    assert not cleared['configured'] and cleared['key_storage'] == 'none'
    configure(client, 'gemini', 'test-gemini-secret')
    assert not configure(client, key=None)['has_api_key']


def test_non_windows_keys_are_session_only(provider, monkeypatch):
    client, api, module = provider
    monkeypatch.setattr(module, '_WINDOWS', False)
    saved = configure(client)
    assert saved['key_storage'] == 'session'
    module._SESSION_KEYS.clear()
    assert not module.get_config(api.ROOT)['has_api_key']


def test_provider_preview_does_not_change_active_configuration(provider):
    client, _, _ = provider
    configure(client, 'gemini', 'test-gemini-secret')
    configure(client)
    preview = good(client.get('/api/agent/config?provider=gemini'))
    assert preview['model'] == 'gemini-2.5-flash' and preview['has_api_key']
    assert good(client.get('/api/agent/config'))['provider'] == 'openai'


def test_windows_keys_survive_session_reset_encrypted(provider):
    client, api, module = provider
    if not module._WINDOWS:
        pytest.skip('Windows DPAPI is not available')
    assert configure(client)['key_storage'] == 'windows'
    module._SESSION_KEYS.clear()
    assert module.get_config(api.ROOT)['has_api_key']


@pytest.mark.parametrize('payload', [
    {'provider': 'untrusted', 'model': 'x', 'api_key': 'private-value'},
    {'provider': 'openai', 'model': 'https://evil.test', 'api_key': 'private-value'},
    {'provider': 'gemini', 'model': '../../foo?key=private-value', 'api_key': 'private-value'},
    {'provider': 'openai', 'model': 'x', 'api_key': 'private-value\nsecret'},
    {'provider': 'openai', 'model': 'x', 'api_key': ['private-value']},
    {'provider': 'openai', 'model': 'x', 'api_key': 'private-value', 'base_url': 'https://example.com'},
    {'provider': 'openai', 'model': 'x', 'api_key': 'private-value', 'clear_api_key': True},
])
def test_invalid_config_never_echoes_secrets(provider, payload):
    client, _, _ = provider
    response = client.put('/api/agent/config', json=payload)
    assert response.status_code == 422
    assert 'private-value' not in response.text


def test_openai_multimodal_request_is_bounded_json_without_tools(provider, monkeypatch):
    client, api, module = provider
    configure(client)
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={'choices': [{
            'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': '{"method":"patchcore"}'}}]})

    fake_http(monkeypatch, module, handler)
    result = module.complete(api.ROOT, 'Return JSON using supported nodes.', 'Find scratches', [
        {'mime_type': 'image/png', 'data': 'aW1hZ2U='}])
    assert result == {'text': '{"method":"patchcore"}', 'provider': 'openai', 'model': 'gpt-4.1-mini'}
    request = requests[0]
    assert str(request.url) == 'https://api.openai.com/v1/chat/completions'
    assert request.headers['authorization'] == 'Bearer test-openai-secret'
    data = json.loads(request.content)
    assert data['messages'][1]['content'][1]['image_url']['url'] == 'data:image/png;base64,aW1hZ2U='
    assert data['response_format'] == {'type': 'json_object'}
    assert data['max_completion_tokens'] <= 8192 and data['store'] is False
    assert 'tools' not in data and 'functions' not in data


def test_gemini_multimodal_uses_native_inline_data_and_private_header(provider, monkeypatch):
    client, api, module = provider
    configure(client, 'gemini', 'test-gemini-secret')
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={'candidates': [{
            'finishReason': 'STOP', 'content': {'role': 'model', 'parts': [
                {'text': 'internal thought', 'thought': True}, {'text': '{"method":"classifier"}'}]}}]})

    fake_http(monkeypatch, module, handler)
    result = module.complete(api.ROOT, 'Return JSON.', 'Sort parts', [
        {'mime_type': 'image/jpeg', 'data': 'aW1hZ2U='}])
    assert result['text'] == '{"method":"classifier"}'
    request = requests[0]
    assert str(request.url) == 'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent'
    assert request.headers['x-goog-api-key'] == 'test-gemini-secret'
    assert 'test-gemini-secret' not in str(request.url)
    data = json.loads(request.content)
    assert data['contents'][0]['parts'][1]['inline_data'] == {'mime_type': 'image/jpeg', 'data': 'aW1hZ2U='}
    assert data['generationConfig']['responseMimeType'] == 'application/json'
    assert data['generationConfig']['maxOutputTokens'] <= 8192
    assert 'tools' not in data


@pytest.mark.parametrize('status', [400, 401, 403, 404, 429, 500, 302])
def test_provider_failures_do_not_return_sensitive_body_or_fallback(provider, monkeypatch, status):
    client, api, module = provider
    configure(client)
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status, text='test-openai-secret user prompt secret',
                              headers={'location': 'https://example.com/leak'})

    fake_http(monkeypatch, module, handler)
    response = client.post('/api/agent/test', json={'message': 'Test'})
    assert response.status_code in (422, 502, 503)
    assert 'test-openai-secret' not in response.text and 'user prompt secret' not in response.text
    assert len(calls) == 1
    assert module.get_config(api.ROOT)['configured']


def test_test_connection_requires_real_response(provider, monkeypatch):
    client, _, module = provider
    assert client.post('/api/agent/test', json={'message': 'Test'}).status_code == 422
    configure(client)
    fake_http(monkeypatch, module, lambda request: httpx.Response(200, json={
        'choices': [{'finish_reason': 'stop', 'message': {'content': '{"message":"connected"}'}}]}))
    response = good(client.post('/api/agent/test', json={'message': 'Test'}))
    assert response['message']
    assert good(client.post('/api/agent/test'))['message']
    fake_http(monkeypatch, module, lambda request: httpx.Response(200, json={'choices': []}))
    assert client.post('/api/agent/test', json={'message': 'Test'}).status_code == 502


@pytest.mark.parametrize('reply', [
    {'choices': [{'finish_reason': 'length', 'message': {'content': '{"unfinished":'}}]},
    {'choices': [{'finish_reason': 'stop', 'message': {'refusal': 'secret', 'content': None}}]},
    {'choices': [{'finish_reason': 'tool_calls', 'message': {'tool_calls': [{'function': 'exec'}]}}]},
])
def test_incomplete_refused_or_tool_replies_fail(provider, monkeypatch, reply):
    client, api, module = provider
    configure(client)
    fake_http(monkeypatch, module, lambda request: httpx.Response(200, json=reply))
    with pytest.raises(HTTPException) as error:
        module.complete(api.ROOT, 'Return JSON.', 'Test', [])
    assert error.value.status_code == 502


def test_transport_timeout_is_safe(provider, monkeypatch):
    client, _, module = provider
    configure(client)

    def handler(request):
        raise httpx.ReadTimeout('test-openai-secret', request=request)

    fake_http(monkeypatch, module, handler)
    response = client.post('/api/agent/test', json={'message': 'Test'})
    assert response.status_code == 504 and 'test-openai-secret' not in response.text


def test_successful_provider_text_cannot_expose_credential(provider, monkeypatch):
    client, api, module = provider
    configure(client)
    fake_http(monkeypatch, module, lambda request: httpx.Response(200, json={
        'choices': [{'finish_reason': 'stop', 'message': {
            'content': '{"summary":"test-openai-secret"}'}}]}))
    result = module.complete(api.ROOT, 'Return JSON.', 'Test', [])
    assert 'test-openai-secret' not in result['text']


@pytest.mark.parametrize('reply', [
    {'candidates': [{'finishReason': 'MAX_TOKENS', 'content': {'parts': [{'text': '{}'}]}}]},
    {'promptFeedback': {'blockReason': 'SAFETY'}},
    {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'thought': True, 'text': 'secret thought'}]}}]},
    {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'functionCall': {'name': 'exec'}}]}}]},
])
def test_gemini_blocked_thinking_or_tool_only_reply_is_not_success(provider, monkeypatch, reply):
    client, api, module = provider
    configure(client, 'gemini', 'test-gemini-secret')
    fake_http(monkeypatch, module, lambda request: httpx.Response(200, json=reply))
    with pytest.raises(HTTPException) as error:
        module.complete(api.ROOT, 'Return JSON.', 'Test', [])
    assert error.value.status_code == 502


def test_oversized_provider_response_is_bounded(provider, monkeypatch):
    client, api, module = provider
    configure(client)
    monkeypatch.setattr(module, 'MAX_RESPONSE_BYTES', 100)
    fake_http(monkeypatch, module, lambda request: httpx.Response(200, text='x' * 101))
    with pytest.raises(HTTPException) as error:
        module.complete(api.ROOT, 'Return JSON.', 'Test', [])
    assert error.value.status_code == 502


def test_completion_session_pins_provider_model_and_key_across_config_edits(provider, monkeypatch):
    client, api, module = provider
    configure(client)
    session = module.prepare_session(api.ROOT)
    configure(client, 'gemini', 'test-gemini-secret')
    configure(client, key='test-replacement-openai-secret', model='different-model')
    configure(client, 'gemini', None)
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop',
            'message': {'content': '{"method":"patchcore"}'}}]})

    fake_http(monkeypatch, module, handler)
    for prompt in ('first request', 'repair invalid JSON'):
        result = module.complete(api.ROOT, 'Return JSON.', prompt, [
            {'mime_type': 'image/png', 'data': 'aW1hZ2U='}], session=session)
        assert result['provider'] == 'openai' and result['model'] == 'gpt-4.1-mini'
    assert len(requests) == 2
    assert all(request.headers['authorization'] == 'Bearer test-openai-secret' for request in requests)
    assert all(str(request.url) == 'https://api.openai.com/v1/chat/completions' for request in requests)
    assert 'test-openai-secret' not in repr(session)
    assert module.get_config(api.ROOT)['provider'] == 'gemini'


def test_completion_session_cannot_be_reused_for_other_data_root(provider, tmp_path):
    client, api, module = provider
    configure(client)
    session = module.prepare_session(api.ROOT)
    with pytest.raises(HTTPException) as error:
        module.complete(tmp_path / 'another-root', 'Return JSON.', 'Test', [], session=session)
    assert error.value.status_code == 422


def test_connection_rejects_stale_displayed_provider_or_model_before_network(provider, monkeypatch):
    client, _, module = provider
    configure(client)
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop',
            'message': {'content': '{"message":"connected"}'}}]})

    fake_http(monkeypatch, module, handler)
    for expected in (
        {'expected_provider': 'gemini', 'expected_model': 'gemini-2.5-flash'},
        {'expected_provider': 'openai', 'expected_model': 'different-model'},
    ):
        response = client.post('/api/agent/test', json=expected)
        assert response.status_code == 409
    assert requests == []
    result = good(client.post('/api/agent/test', json={
        'expected_provider': 'openai', 'expected_model': 'gpt-4.1-mini'}))
    assert result['message'] and len(requests) == 1


def test_connection_uses_checked_snapshot_when_active_provider_changes(provider, monkeypatch):
    client, api, module = provider
    configure(client)
    original = module.prepare_session
    requests = []

    def switch_after_snapshot(root):
        snapshot = original(root)
        module.save_config(api.ROOT, module.ConfigureAgent(
            provider='gemini', model='gemini-2.5-flash', api_key='test-gemini-secret'))
        return snapshot

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop',
            'message': {'content': '{"message":"connected"}'}}]})

    monkeypatch.setattr(module, 'prepare_session', switch_after_snapshot)
    fake_http(monkeypatch, module, handler)
    good(client.post('/api/agent/test', json={
        'expected_provider': 'openai', 'expected_model': 'gpt-4.1-mini'}))
    assert len(requests) == 1
    assert str(requests[0].url) == 'https://api.openai.com/v1/chat/completions'
    assert requests[0].headers['authorization'] == 'Bearer test-openai-secret'
