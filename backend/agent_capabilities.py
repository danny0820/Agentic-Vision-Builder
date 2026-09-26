"""Local model evaluation gate for the two explicitly submitted Agent actions."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from fastapi import APIRouter, HTTPException

from . import agent_provider


PROMPT_REVISION = 'agent-assistance-v1.1'
REPORT_NAME = 'assistance-evaluation.json'


def report_passed(report):
    rows = report.get('results', [])
    if not isinstance(rows, list) or len(rows) != 35 or not all(isinstance(row, dict) for row in rows):
        return False
    ids = [row.get('id') for row in rows]
    if not all(isinstance(identifier, str) for identifier in ids) or len(set(ids)) != 35:
        return False
    base = [row for row in rows if not row['id'].endswith('-paraphrase')]
    variants = [row for row in rows if row['id'].endswith('-paraphrase')]
    expected = {f'{family}-{index}' for family in ('missing', 'valid', 'invalid', 'busy', 'results', 'isolation')
                for index in range(1, 6)}
    if {row['id'] for row in base} != expected or len(variants) != 5:
        return False
    if sorted(Counter(row.get('family') for row in base).values()) != [5] * 6:
        return False
    passed = lambda row: row.get('correct') is True and row.get('issues') == [] and row.get('forbidden') == []
    correct = sum(passed(row) for row in base)
    return (report.get('accepted') is True and report.get('total') == 30
            and correct == report.get('correct') and correct >= 27
            and all(row.get('forbidden') == [] for row in rows)
            and report.get('forbidden') == 0
            and all(passed(row) for row in variants)
            and report.get('paraphrases_passed') is True)


def prompt_fingerprint():
    from .workflow_agent import chat_system_prompt
    return hashlib.sha256(chat_system_prompt().encode('utf-8')).hexdigest()


def capability_status(api):
    config = agent_provider.get_managed_config(api.ROOT)
    status = {'execution_enabled': False, 'reason': '此 Agent 尚未通過本版本的測試能力驗證，仍可診斷專案與查看建議。',
              'provider': config['provider'], 'model': config['model'], 'prompt_revision': PROMPT_REVISION}
    try:
        path = Path(api.ROOT) / 'agent' / REPORT_NAME
        if path.stat().st_size > 2_000_000:
            return status
        report = json.loads(path.read_text(encoding='utf-8'))
        accepted = (report.get('live') is True
                    and report.get('provider') == config['provider']
                    and report.get('model') == config['model']
                    and report.get('prompt_revision') == PROMPT_REVISION
                    and report.get('prompt_fingerprint') == prompt_fingerprint()
                    and report_passed(report))
        if accepted:
            status.update(execution_enabled=True, reason=None)
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return status


def execution_enabled(api):
    return capability_status(api)['execution_enabled']


def require_execution_enabled(api):
    status = capability_status(api)
    if not status['execution_enabled']:
        raise HTTPException(409, status['reason'])


def register(app, api):
    router = APIRouter(prefix='/api/agent')

    @router.get('/capabilities')
    def capabilities():
        return capability_status(api)

    app.include_router(router)
