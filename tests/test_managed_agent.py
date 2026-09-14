import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import agent_provider as provider


@pytest.fixture
def managed(tmp_path, monkeypatch):
    for name in ('GEMINI_API_KEY', 'GEMINI_MODEL', 'OPENAI_API_KEY', 'OPENAI_MODEL'):
        monkeypatch.delenv(name, raising=False)
    app = FastAPI()
    provider.register(app, SimpleNamespace(ROOT=tmp_path))
    with TestClient(app) as client:
        yield tmp_path, client


def test_default_is_fixed_gemini_and_browser_cannot_configure(managed):
    root, client = managed
    config = client.get('/api/agent/config').json()
    assert config['provider'] == 'gemini'
    assert config['model'] == provider.DEFAULT_GEMINI_MODEL
    assert not config['configured']
    response = client.put('/api/agent/config', json={
        'provider': 'openai', 'model': 'other', 'api_key': 'private-test-key'})
    assert response.status_code == 405
    assert 'private-test-key' not in response.text
    assert not provider._state_path(root).exists()


def test_runtime_ignores_legacy_provider_model_and_uses_managed_key(managed, monkeypatch):
    root, client = managed
    provider.save_config(root, provider.ConfigureAgent(
        provider='gemini', model='old-gemini-model', api_key='managed-gemini-key'))
    provider.save_config(root, provider.ConfigureAgent(
        provider='openai', model='old-openai-model', api_key='other-provider-key'))
    monkeypatch.setenv('GEMINI_MODEL', 'unexpected-environment-model')
    config = client.get('/api/agent/config?provider=openai').json()
    assert config['provider'] == 'gemini'
    assert config['model'] == provider.DEFAULT_GEMINI_MODEL
    assert config['configured']
    assert 'managed-gemini-key' not in json.dumps(config)
    session = provider.prepare_session(root)
    assert session.provider == 'gemini' and session.model == provider.DEFAULT_GEMINI_MODEL
    assert session.key == 'managed-gemini-key'
    assert 'managed-gemini-key' not in repr(session)


def test_environment_key_needs_no_model_configuration(managed, monkeypatch):
    root, client = managed
    monkeypatch.setenv('GEMINI_API_KEY', 'server-environment-key')
    config = client.get('/api/agent/config').json()
    assert config['configured'] and config['key_storage'] == 'environment'
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={'candidates': [{'finishReason': 'STOP',
            'content': {'parts': [{'text': '{"message":"connected"}'}]}}]})

    original = httpx.Client
    monkeypatch.setattr(provider, '_client', lambda: original(transport=httpx.MockTransport(respond)))
    assert client.post('/api/agent/test').status_code == 200
    assert len(requests) == 1
    assert requests[0].headers['x-goog-api-key'] == 'server-environment-key'
    assert str(requests[0].url) == provider.GEMINI_ENDPOINT.format(model=provider.DEFAULT_GEMINI_MODEL)
