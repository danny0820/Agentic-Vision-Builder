"""Gemini generateContent transport for multi-step Agent runs.

Only registry-declared functions can be requested; the runtime validates and
executes them. Model content parts are returned verbatim so thought
signatures can be sent back in their original positions (Gemini 3).
"""
from dataclasses import dataclass, field
import json
from typing import Literal

from fastapi import HTTPException

from . import agent_provider


ThinkingLevel = Literal['minimal', 'low', 'medium', 'high']
MAX_OUTPUT_TOKENS = 8192


@dataclass
class GeminiTurn:
    content: dict
    calls: list[dict] = field(default_factory=list)
    thoughts: str = ''
    text: str = ''
    usage: dict = field(default_factory=dict)
    finish_reason: str = ''


def _usage(meta):
    meta = meta if isinstance(meta, dict) else {}

    def number(key):
        value = meta.get(key, 0)
        return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0

    prompt, cached = number('promptTokenCount'), number('cachedContentTokenCount')
    output, thoughts = number('candidatesTokenCount'), number('thoughtsTokenCount')
    return {'prompt': prompt, 'cached': min(cached, prompt), 'output': output, 'thoughts': thoughts,
            'total': number('totalTokenCount') or prompt + output + thoughts}


def _redact(value, key):
    if isinstance(value, str):
        return value.replace(key, '[REDACTED]')
    if isinstance(value, list):
        return [_redact(item, key) for item in value]
    if isinstance(value, dict):
        return {name: _redact(item, key) for name, item in value.items()}
    return value


def history_parts(parts):
    """Keep signatures and calls verbatim; drop unsigned thought-summary text."""
    kept = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get('thought') and 'text' in part and 'thoughtSignature' not in part:
            continue
        kept.append(part)
    return kept


def generate(session, *, system: str, contents: list[dict], declarations: list[dict],
             allowed: list[str] | None = None, thinking_level: ThinkingLevel = 'low',
             include_thoughts: bool = False, max_output_tokens: int = MAX_OUTPUT_TOKENS,
             media_low: bool = False) -> GeminiTurn:
    if session is None or session.provider != 'gemini':
        raise HTTPException(503, 'Gemini 服務尚未就緒，請聯絡系統管理員。')
    generation = {'maxOutputTokens': max_output_tokens,
                  'thinkingConfig': {'thinkingLevel': thinking_level, 'includeThoughts': include_thoughts}}
    if media_low:
        generation['mediaResolution'] = 'MEDIA_RESOLUTION_LOW'
    calling = {'mode': 'ANY'}
    if allowed:
        calling['allowedFunctionNames'] = allowed
    payload = {
        'systemInstruction': {'parts': [{'text': system}]},
        'contents': contents,
        'tools': [{'functionDeclarations': declarations}],
        'toolConfig': {'functionCallingConfig': calling},
        'generationConfig': generation,
    }
    url = agent_provider.GEMINI_ENDPOINT.format(model=session.model)
    headers = {'x-goog-api-key': session.key}
    try:
        result = agent_provider._post(url, headers, payload)
    except HTTPException as exc:
        # Older model revisions reject thinkingLevel; retry once without it.
        if 'HTTP 400' not in str(exc.detail):
            raise
        payload['generationConfig'] = {key: value for key, value in generation.items() if key != 'thinkingConfig'}
        if include_thoughts:
            payload['generationConfig']['thinkingConfig'] = {'includeThoughts': True}
        result = agent_provider._post(url, headers, payload)
    # A rejected reply still cost tokens; failures carry them as `exc.usage`.
    usage = _usage(result.get('usageMetadata'))
    try:
        candidate = result['candidates'][0]
        reason = candidate.get('finishReason', '')
        if reason == 'MAX_TOKENS':
            raise HTTPException(502, 'Gemini 回覆達到長度上限而中斷；請把需求拆小後重試。')
        if reason == 'MALFORMED_FUNCTION_CALL':
            raise ValueError('malformed function call')
        if reason not in ('STOP', ''):
            raise HTTPException(502, f'Gemini 未完成回覆（{reason[:40]}）；請調整描述後重試。')
        content = candidate.get('content') or {}
        parts = content.get('parts') or []
        if not isinstance(parts, list):
            raise ValueError('invalid parts')
    except HTTPException as exc:
        exc.usage = usage
        raise
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        error = HTTPException(502, 'Gemini 未回傳可執行的步驟；請重新送出或換個說法。')
        error.usage = usage
        raise error from None
    key = session.key
    calls, thoughts, text = [], [], []
    for part in parts:
        if not isinstance(part, dict):
            continue
        call = part.get('functionCall')
        if isinstance(call, dict) and isinstance(call.get('name'), str):
            args = call.get('args') if isinstance(call.get('args'), dict) else {}
            calls.append({'id': call.get('id'), 'name': call['name'], 'args': _redact(args, key)})
        elif isinstance(part.get('text'), str):
            (thoughts if part.get('thought') else text).append(part['text'])
    model_content = {'role': 'model', 'parts': history_parts(parts)}
    if key and key in json.dumps(model_content, ensure_ascii=False):
        model_content = _redact(model_content, key)
    return GeminiTurn(content=model_content, calls=calls,
                      thoughts=_redact('\n'.join(thoughts).strip(), key),
                      text=_redact(''.join(text).strip(), key),
                      usage=usage, finish_reason=reason)
