"""Official multimodal API transports and private local Agent credentials.

This module only sends messages to fixed provider endpoints. It exposes no
filesystem, shell, browser, code execution or model tool-calling capability.
"""

import base64
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import random
import sys
import tempfile
import threading
import time
from typing import Literal

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator


Provider = Literal['openai', 'gemini']
OPENAI_ENDPOINT = 'https://api.openai.com/v1/chat/completions'
GEMINI_ENDPOINT = 'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
DEFAULT_GEMINI_MODEL = 'gemini-3.5-flash'
MAX_RESPONSE_BYTES = 1024 * 1024
MAX_OUTPUT_TOKENS = 8192
MAX_CODE_OUTPUT_TOKENS = 32768
_WINDOWS = sys.platform == 'win32'
_LOCK = threading.RLock()
_SESSION_KEYS: dict[tuple[str, str], str] = {}
_KEY_ENV = {'openai': 'OPENAI_API_KEY', 'gemini': 'GEMINI_API_KEY'}
_MODEL_ENV = {'openai': 'OPENAI_MODEL', 'gemini': 'GEMINI_MODEL'}


@dataclass(frozen=True)
class _ProviderSession:
    root: str
    provider: Provider
    model: str
    key: str = field(repr=False)


class AgentRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def safe_validation(request):
            try:
                return await handler(request)
            except RequestValidationError:
                # Pydantic's default response contains submitted input, including
                # the entire request on cross-field validation failures.
                raise HTTPException(422, 'Agent 設定格式不正確，請檢查服務商、模型與 API 金鑰。') from None

        return safe_validation


def _model_name(value):
    value = value.strip()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,149}', value) or '..' in value:
        raise ValueError('請填入有效的模型 ID')
    return value


class ConfigureAgent(BaseModel):
    model_config = ConfigDict(extra='forbid')
    provider: Provider
    model: str = Field(min_length=1, max_length=150)
    api_key: SecretStr | None = None
    clear_api_key: bool = Field(default=False, strict=True)

    _model = field_validator('model')(_model_name)

    @field_validator('api_key')
    @classmethod
    def valid_key(cls, value):
        if value is None:
            return None
        raw = value.get_secret_value().strip()
        if not re.fullmatch(r'[\x21-\x7e]{1,4096}', raw):
            raise ValueError('API 金鑰格式不正確')
        return SecretStr(raw)

    @model_validator(mode='after')
    def one_key_action(self):
        if self.clear_api_key and self.api_key is not None:
            raise ValueError('請選擇保存或清除 API 金鑰')
        return self


class TestConnection(BaseModel):
    model_config = ConfigDict(extra='forbid')
    message: str = Field(default='Test connection', min_length=1, max_length=500)
    expected_provider: Provider | None = None
    expected_model: str | None = Field(default=None, min_length=1, max_length=150)


def _state_path(root):
    return Path(root).resolve() / 'agent' / 'config.json'


def _load_state(root):
    path = _state_path(root)
    if not path.exists():
        return {'provider': 'openai', 'providers': {}}
    try:
        if path.stat().st_size > 1024 * 1024:
            raise ValueError('oversized config')
        state = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(state, dict) or state.get('provider') not in _KEY_ENV:
            raise ValueError('invalid provider')
        providers = state.get('providers')
        if not isinstance(providers, dict):
            raise ValueError('invalid providers')
        for provider, entry in providers.items():
            if provider not in _KEY_ENV or not isinstance(entry, dict):
                raise ValueError('invalid entry')
            if entry.get('model'):
                _model_name(entry['model'])
            if 'encrypted_key' in entry and not isinstance(entry['encrypted_key'], str):
                raise ValueError('invalid stored key')
        return state
    except (OSError, ValueError, TypeError, AttributeError):
        raise HTTPException(500, '無法讀取本機 Agent 設定。') from None


def _write_state(root, state):
    path = _state_path(root)
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.config-', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(state, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        if not _WINDOWS:
            temporary.chmod(0o600)
        os.replace(temporary, path)
    except OSError:
        raise HTTPException(500, '無法保存本機 Agent 設定。') from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _protect(value: bytes, decrypt=False):
    """DPAPI CurrentUser binding; only encrypted ciphertext reaches disk."""
    class DataBlob(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('data', ctypes.POINTER(ctypes.c_ubyte))]

    crypt = ctypes.WinDLL('Crypt32.dll', use_last_error=True)
    kernel = ctypes.WinDLL('Kernel32.dll', use_last_error=True)
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    incoming = ctypes.create_string_buffer(value)
    source = DataBlob(len(value), ctypes.cast(incoming, ctypes.POINTER(ctypes.c_ubyte)))
    output = DataBlob()
    operation = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    operation.argtypes = [ctypes.POINTER(DataBlob), ctypes.c_void_p,
                          ctypes.POINTER(DataBlob), ctypes.c_void_p, ctypes.c_void_p,
                          wintypes.DWORD, ctypes.POINTER(DataBlob)]
    operation.restype = wintypes.BOOL
    # CRYPTPROTECT_UI_FORBIDDEN avoids dialogs in the service process.
    if not operation(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(output)):
        raise OSError('Windows credential encryption unavailable')
    try:
        return ctypes.string_at(output.data, output.size)
    finally:
        kernel.LocalFree(output.data)


def _credential(root, provider, entry):
    session = _SESSION_KEYS.get((str(Path(root).resolve()), provider))
    if session:
        return session, 'session'
    encrypted = entry.get('encrypted_key')
    if encrypted:
        if _WINDOWS:
            try:
                secret = _protect(base64.b64decode(encrypted, validate=True), decrypt=True).decode('utf-8')
                return secret, 'windows'
            except (OSError, ValueError, UnicodeError):
                pass
        # A key bound to another Windows user must not silently fall back to
        # another credential. The configuration remains editable to replace it.
        return None, 'none'
    if entry.get('use_environment', True):
        secret = os.environ.get(_KEY_ENV[provider], '').strip()
        if secret and re.fullmatch(r'[\x21-\x7e]{1,4096}', secret):
            return secret, 'environment'
    return None, 'none'


def _snapshot(root, provider=None):
    state = _load_state(root)
    provider = provider or state['provider']
    if provider not in _KEY_ENV:
        raise HTTPException(422, '不支援此 Agent 服務商。')
    entry = state['providers'].get(provider, {})
    model = entry.get('model', os.environ.get(_MODEL_ENV[provider], '').strip())
    if model:
        try:
            model = _model_name(model)
        except (ValueError, TypeError, AttributeError):
            model = ''
    key, storage = _credential(root, provider, entry)
    return {'provider': provider, 'model': model, 'has_api_key': bool(key),
            'configured': bool(key and model), 'key_storage': storage}, key


def get_config(root, provider=None):
    with _LOCK:
        return _snapshot(root, provider)[0]


def _managed_snapshot(root):
    # Runtime selection is application-owned. Legacy provider/model settings
    # remain readable only for credential migration, never as runtime overrides.
    state = _load_state(root)
    key, storage = _credential(root, 'gemini', state['providers'].get('gemini', {}))
    return {'provider': 'gemini', 'model': DEFAULT_GEMINI_MODEL,
            'has_api_key': bool(key), 'configured': bool(key), 'key_storage': storage}, key


def get_managed_config(root):
    with _LOCK:
        return _managed_snapshot(root)[0]


def prepare_session(root):
    """Pin one request's destination and credential, including any repair call."""
    with _LOCK:
        config, key = _managed_snapshot(root)
        if not config['configured']:
            raise HTTPException(503, 'Gemini 服務尚未就緒，請聯絡系統管理員。')
        return _ProviderSession(str(Path(root).resolve()), config['provider'], config['model'], key)


def save_config(root, payload):
    with _LOCK:
        state = _load_state(root)
        state['provider'] = payload.provider
        entry = state['providers'].setdefault(payload.provider, {})
        entry['model'] = payload.model
        session_id = (str(Path(root).resolve()), payload.provider)
        new_key = payload.api_key.get_secret_value() if payload.api_key else None
        if payload.clear_api_key or new_key is not None:
            entry.pop('encrypted_key', None)
            entry['use_environment'] = False
        if new_key is not None and _WINDOWS:
            try:
                entry['encrypted_key'] = base64.b64encode(_protect(new_key.encode('utf-8'))).decode('ascii')
            except OSError:
                raise HTTPException(500, 'Windows 無法加密 API 金鑰，設定尚未保存。') from None
        _write_state(root, state)
        if payload.clear_api_key or new_key is not None:
            _SESSION_KEYS.pop(session_id, None)
        if new_key is not None and not _WINDOWS:
            _SESSION_KEYS[session_id] = new_key
        return _snapshot(root)[0]


def _client():
    return httpx.Client(timeout=httpx.Timeout(90, connect=10), follow_redirects=False)


def _post(url, headers, payload):
    provider = 'Gemini' if url.startswith('https://generativelanguage.googleapis.com/') else 'OpenAI'
    try:
        with _client() as client:
            for attempt in range(2):
                with client.stream('POST', url, headers=headers, json=payload) as response:
                    status = response.status_code
                    if 200 <= status < 300:
                        content = bytearray()
                        for chunk in response.iter_bytes():
                            content.extend(chunk)
                            if len(content) > MAX_RESPONSE_BYTES:
                                raise HTTPException(502, 'Agent API 回覆超過大小限制，請縮小需求後重試。')
                        result = json.loads(content)
                        if not isinstance(result, dict):
                            raise ValueError('invalid response')
                        return result
                    # Only expose known status names. Raw upstream messages can
                    # echo credentials, submitted images, prompts or proxy HTML.
                    content = bytearray()
                    for chunk in response.iter_bytes():
                        content.extend(chunk[:16385 - len(content)])
                        if len(content) > 16384:
                            break
                    code = ''
                    try:
                        error = json.loads(content).get('error', {})
                        candidate = error.get('status', '')
                        if candidate in ('INVALID_ARGUMENT', 'FAILED_PRECONDITION', 'OUT_OF_RANGE',
                                         'UNAUTHENTICATED', 'PERMISSION_DENIED', 'NOT_FOUND',
                                         'RESOURCE_EXHAUSTED', 'INTERNAL', 'UNAVAILABLE', 'DEADLINE_EXCEEDED'):
                            code = f' / {candidate}'
                    except (ValueError, AttributeError, TypeError):
                        pass
                    transient = status in (500, 502, 503, 504)
                    if not transient or attempt:
                        if status in (401, 403):
                            message = '驗證或權限失敗；請聯絡系統管理員檢查 API 金鑰及模型存取權限。'
                        elif status in (400, 404, 422):
                            message = '請求或模型設定不受支援；請聯絡系統管理員檢查模型 ID、API 版本與請求參數。'
                        elif status in (402, 429):
                            message = '配額、付款或請求頻率受限；請檢查服務商用量與配額後再重試。'
                        elif transient:
                            message = '服務暫時失敗，已自動重試 1 次仍未完成；請稍後重試。若持續失敗，請縮小需求並聯絡系統管理員。'
                        else:
                            message = '未能完成請求；請將此狀態碼提供給系統管理員檢查。'
                        raise HTTPException(502, f'{provider} API（HTTP {status}{code}）：{message}')
                # Generation has no tool side effects. Retry only explicit
                # transient server errors, once, after releasing the response.
                time.sleep(1 + random.uniform(0, .25))
    except httpx.TimeoutException:
        raise HTTPException(504, 'Agent API 回覆逾時，請稍後重試或改用較快的模型。') from None
    except httpx.HTTPError:
        raise HTTPException(502, '無法連線到 Agent API，請檢查網路連線。') from None
    except (ValueError, UnicodeError):
        raise HTTPException(502, 'Agent API 回覆格式無法解析。') from None


def _usage(provider, result) -> dict:
    """Token counts of one reply as {prompt, cached, output, thoughts}; missing fields count as 0."""
    meta = result.get('usageMetadata' if provider == 'gemini' else 'usage')
    meta = meta if isinstance(meta, dict) else {}

    def number(value):
        return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else 0

    if provider == 'gemini':
        prompt, cached = number(meta.get('promptTokenCount')), number(meta.get('cachedContentTokenCount'))
        output, thoughts = number(meta.get('candidatesTokenCount')), number(meta.get('thoughtsTokenCount'))
    else:
        details, reasoning = (value if isinstance(value, dict) else {} for value in (
            meta.get('prompt_tokens_details'), meta.get('completion_tokens_details')))
        prompt, cached = number(meta.get('prompt_tokens')), number(details.get('cached_tokens'))
        thoughts = number(reasoning.get('reasoning_tokens'))
        output = max(number(meta.get('completion_tokens')) - thoughts, 0)
    return {'prompt': prompt, 'cached': min(cached, prompt), 'output': output, 'thoughts': thoughts}


def complete(root, system: str, prompt: str, images: list[dict], *, session=None,
             max_output_tokens=MAX_OUTPUT_TOKENS):
    if (isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int)
            or not 1 <= max_output_tokens <= MAX_CODE_OUTPUT_TOKENS):
        raise HTTPException(422, 'Agent 回覆 token 上限必須為 1 到 32768 的整數')
    selected = prepare_session(root) if session is None else session
    if not isinstance(selected, _ProviderSession) or selected.root != str(Path(root).resolve()):
        raise HTTPException(422, 'Agent 設定工作階段不符，請重新產生流程。')
    key = selected.key
    if not isinstance(images, list) or len(images) > 4:
        raise HTTPException(422, '每次最多使用 4 張參考圖片。')
    for image in images:
        if (not isinstance(image, dict) or image.get('mime_type') not in ('image/png', 'image/jpeg', 'image/webp')
                or not isinstance(image.get('data'), str) or len(image['data']) > 12 * 1024 * 1024):
            raise HTTPException(422, '參考圖片格式或大小不正確。')
        try:
            base64.b64decode(image['data'], validate=True)
        except ValueError:
            raise HTTPException(422, '參考圖片編碼不正確。') from None
    provider, model = selected.provider, selected.model
    if provider == 'openai':
        content = [{'type': 'text', 'text': prompt}]
        content.extend({'type': 'image_url', 'image_url': {
            'url': f'data:{image["mime_type"]};base64,{image["data"]}'}} for image in images)
        result = _post(OPENAI_ENDPOINT, {'Authorization': f'Bearer {key}'}, {
            'model': model, 'messages': [{'role': 'system', 'content': system},
                                       {'role': 'user', 'content': content}],
            'response_format': {'type': 'json_object'},
            'max_completion_tokens': max_output_tokens, 'store': False,
        })
        try:
            choice = result['choices'][0]
            if choice.get('finish_reason') == 'length':
                raise HTTPException(502, 'Agent 回覆達到長度上限而中斷；請拆成較小的節點需求後重試。')
            message = choice['message']
            if choice.get('finish_reason') != 'stop' or message.get('refusal') or message.get('tool_calls'):
                raise ValueError('incomplete or refused response')
            text = message['content']
        except (KeyError, IndexError, TypeError, AttributeError, ValueError):
            raise HTTPException(502, 'Agent 未完成有效回覆；請調整描述或模型後重試。') from None
    else:
        parts = [{'text': prompt}]
        parts.extend({'inline_data': {'mime_type': image['mime_type'], 'data': image['data']}} for image in images)
        result = _post(GEMINI_ENDPOINT.format(model=model), {'x-goog-api-key': key}, {
            'systemInstruction': {'parts': [{'text': system}]},
            'contents': [{'role': 'user', 'parts': parts}],
            'generationConfig': {'responseMimeType': 'application/json', 'maxOutputTokens': max_output_tokens},
        })
        try:
            candidate = result['candidates'][0]
            if candidate.get('finishReason') == 'MAX_TOKENS':
                raise HTTPException(502, 'Agent 回覆達到長度上限而中斷；請拆成較小的節點需求後重試。')
            if candidate.get('finishReason') != 'STOP':
                raise ValueError('incomplete or refused response')
            text = ''.join(part['text'] for part in candidate['content']['parts']
                           if 'text' in part and not part.get('thought'))
        except (KeyError, IndexError, TypeError, AttributeError, ValueError):
            raise HTTPException(502, 'Agent 未完成有效回覆；請調整描述或模型後重試。') from None
    if not isinstance(text, str) or not text.strip():
        raise HTTPException(502, 'Agent 沒有回傳可使用的內容。')
    # Even a misbehaving upstream must not reflect the authentication header
    # into a persisted workflow plan or the browser response.
    return {'text': text.strip().replace(key, '[REDACTED]'), 'provider': provider, 'model': model,
            'usage': _usage(provider, result)}


def register(app, api):
    router = APIRouter(prefix='/api/agent', route_class=AgentRoute)

    @router.get('/config')
    def config():
        return get_managed_config(api.ROOT)

    @router.post('/test')
    def test_connection(payload: TestConnection | None = None):
        session = prepare_session(api.ROOT)
        if payload and (
            (payload.expected_provider is not None and payload.expected_provider != session.provider)
            or (payload.expected_model is not None and payload.expected_model != session.model)
        ):
            raise HTTPException(409, 'Agent 服務已更新，請重新載入頁面後再試。')
        result = complete(api.ROOT,
                          'Test the API connection. Reply only with JSON: {"message":"connected"}.',
                          payload.message if payload else 'Test connection', [], session=session)
        try:
            if not isinstance(json.loads(result['text']), dict):
                raise ValueError('invalid response')
        except ValueError:
            raise HTTPException(502, 'API 已回應，但模型沒有提供有效的 JSON 回覆。') from None
        return {'message': 'API 連線成功，可開始建立流程。'}

    app.include_router(router)
