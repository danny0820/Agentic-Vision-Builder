"""Conversation-control tools: plan checklist, questions and the final reply."""
from pydantic import Field, field_validator

from .registry import Args, ToolContext, ToolResult, humanize, tool


Short = Field(min_length=1, max_length=40)


class Analysis(Args):
    observations: list[str] = Field(default_factory=list, max_length=3,
                                    description='從專案狀態或需求看到的事實（每項 30 字內）')
    decision: str = Field(default='', max_length=160, description='據此選擇的做法與原因')


class PlanArgs(Args):
    todos: list[str] = Field(min_length=1, max_length=8,
                             description='依序列出這次要完成的步驟（每項 20 字內，對方看得懂的動作）')
    analysis: Analysis | None = Field(default=None, description='顯示為「我的判斷」；繁體中文')

    @field_validator('todos')
    @classmethod
    def clean(cls, values):
        cleaned = [value.strip()[:40] for value in values if isinstance(value, str) and value.strip()]
        if not cleaned:
            raise ValueError('至少需要一個步驟')
        return cleaned


@tool('plan.set', title='列出計畫', domain='meta', risk='R0', executor='server', args=PlanArgs,
      needs_project=False, annotate=False,
      description='多步任務開始時先列出 2–8 個待辦；之後每個工具呼叫的 todo 填它推進的待辦索引（從 0 起算，第一項是 0）。'
                  '單步問答不要使用。',
      describe=lambda args: f'列出 {len(args.todos)} 個步驟的計畫')
def plan_set(ctx: ToolContext, args: PlanArgs):
    ctx.run['todos'] = [{'text': humanize(text, ctx) or text, 'status': 'pending'} for text in args.todos]
    ctx.emit('todos', {'todos': ctx.run['todos']})
    if args.analysis and (args.analysis.observations or args.analysis.decision.strip()):
        # Shown to you: refs such as p3 or vid4 become readable names.
        ctx.run['analysis'] = {'observations': [humanize(item.strip(), ctx)[:80]
                                                for item in args.analysis.observations if item.strip()],
                               'decision': humanize(args.analysis.decision.strip(), ctx)}
        ctx.emit('analysis', ctx.run['analysis'])
    return ToolResult(summary='已列出計畫', data={'todos': len(args.todos)})


class Insight(Args):
    observations: list[str] = Field(default_factory=list, max_length=3,
                                    description='工具結果中看到的具體事實（每項 40 字內）')
    inference: str = Field(default='', max_length=200, description='由觀察推出的判斷')
    decision: str = Field(default='', max_length=200, description='因此採取或建議的做法')


class RespondArgs(Args):
    message: str = Field(min_length=1, max_length=1500,
                         description='給使用者的最終回覆（繁體中文、直接稱呼「你」，簡潔，可用 - 條列）')
    suggestions: list[str] = Field(default_factory=list, max_length=3,
                                   description='使用者下一步可直接點選送出的短句（每項 20 字內）')
    insight: Insight | None = Field(default=None,
                                    description='只有根據工具結果做出判斷時才填；觀察必須來自本次讀到的資料')

    @field_validator('suggestions')
    @classmethod
    def clean_suggestions(cls, values):
        return [value.strip()[:30] for value in values if isinstance(value, str) and value.strip()][:3]


@tool('respond', title='回覆', domain='meta', risk='R0', executor='server', args=RespondArgs,
      needs_project=False, annotate=False,
      description='結束這次任務並回覆使用者。所有工作完成、需要使用者自行操作的交棒已結束，或無法繼續時呼叫。',
      describe=lambda args: '整理回覆')
def respond(ctx: ToolContext, args: RespondArgs):
    insight = args.insight.model_dump() if args.insight and (
        args.insight.observations or args.insight.inference or args.insight.decision) else None
    if insight:
        insight = {'observations': [humanize(item, ctx) for item in insight['observations']],
                   'inference': humanize(insight['inference'], ctx), 'decision': humanize(insight['decision'], ctx)}
    ctx.run['final'] = {'message': humanize(args.message.strip(), ctx),
                        'suggestions': [humanize(item, ctx) for item in args.suggestions], 'insight': insight}
    return ToolResult(summary='已回覆', data={'delivered': True})


class AskArgs(Args):
    question: str = Field(min_length=1, max_length=200, description='需要使用者決定的單一問題')
    options: list[str] = Field(min_length=2, max_length=4, description='2–4 個簡短選項，可含「還不確定」')

    @field_validator('options')
    @classmethod
    def unique(cls, values):
        cleaned = [value.strip()[:40] for value in values if isinstance(value, str) and value.strip()]
        if len(cleaned) < 2 or len(set(cleaned)) != len(cleaned):
            raise ValueError('選項需為 2–4 個且不可重複')
        return cleaned


@tool('ask_user', title='詢問你', domain='meta', risk='R0', executor='pause', args=AskArgs,
      needs_project=False,
      description='只有缺少的資訊會改變做法、且無法從專案狀態推得時才詢問；一次只問一題。',
      describe=lambda args: f'詢問：{args.question[:40]}')
def ask_user(ctx: ToolContext, args: AskArgs):
    return {'kind': 'question', 'question': args.question.strip(), 'options': args.options}
