"""Exercise provider error handling with controlled external HTTP responses."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import httpx
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import agent_provider


def main():
    results = []

    def check(name, statuses, expected, expected_calls):
        requests = []
        secret = 'secret-never-return-to-browser'

        def respond(request):
            requests.append(request)
            status = statuses[min(len(requests) - 1, len(statuses) - 1)]
            if status == 200:
                return httpx.Response(200, json={'response': 'ready'})
            state = {500: 'INTERNAL', 503: 'UNAVAILABLE', 400: 'INVALID_ARGUMENT',
                     403: 'PERMISSION_DENIED', 429: 'RESOURCE_EXHAUSTED'}[status]
            return httpx.Response(status, json={'error': {'code': status, 'status': state,
                                                        'message': f'Unexpected {secret}'}})

        def client():
            return httpx.Client(transport=httpx.MockTransport(respond))

        try:
            with patch.object(agent_provider, '_client', client):
                try:
                    value = agent_provider._post(agent_provider.GEMINI_ENDPOINT.format(model='model'),
                                                 {'x-goog-api-key': secret}, {'request': 'example'})
                except HTTPException as exc:
                    assert expected != 'success', exc.detail
                    assert expected in exc.detail and f'HTTP {statuses[-1]}' in exc.detail, exc.detail
                    assert secret not in exc.detail, 'Provider message reflected credentials'
                else:
                    assert expected == 'success', value
                    assert value == {'response': 'ready'}, value
                assert len(requests) == expected_calls, f'Expected {expected_calls} attempts, got {len(requests)}'
        except Exception as exc:
            results.append({'check': name, 'passed': False, 'error': str(exc)})
        else:
            results.append({'check': name, 'passed': True})

    check('recover a transient provider error', [503, 200], 'success', 2)
    check('stop after one retry and retain sanitized upstream diagnosis', [500], 'INTERNAL', 2)
    check('reject invalid request without retry', [400], 'INVALID_ARGUMENT', 1)
    check('reject invalid credential without retry or secret reflection', [403], 'PERMISSION_DENIED', 1)
    check('do not repeatedly consume an exhausted quota', [429], 'RESOURCE_EXHAUSTED', 1)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if all(row['passed'] for row in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
