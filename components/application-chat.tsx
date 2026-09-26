'use client';

import { useEffect, useRef, useState } from 'react';
import { Send, Square } from 'lucide-react';
import { api } from '@/lib/inspection';
import { errorText } from '@/lib/custom-flow';
import type {
  AgentApplicationPlan,
  AgentChatReply,
  AgentConfig,
  ApplicationDraft,
} from '@/lib/agent';
import StudioButton from '@/components/studio-button';
import './agent-workbench.css';

export function applicationContext(draft: ApplicationDraft) {
  return JSON.stringify({
    name: draft.name,
    nodes: draft.nodes.map(({ id, position, data }) => ({
      id,
      position,
      data: {
        kind: data.kind,
        label: data.label,
        artifact_id: data.artifact_id,
        version_id: data.version_id,
        definition_id: data.definition_id,
        definition_version: data.definition_version,
        params: data.params,
      },
    })),
    edges: draft.edges.map(({ id, source, target }) => ({
      id,
      source,
      target,
    })),
  });
}

type Message = {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  notes?: string[];
  questions?: AgentChatReply['questions'];
};

export default function ApplicationChat({
  draft,
  disabled,
  onApply,
  onCreateNode,
  createdNodes,
  externalNodeRequest,
}: {
  draft: ApplicationDraft;
  disabled: boolean;
  onApply: (plan: AgentApplicationPlan, expected: string) => boolean;
  onCreateNode: (request: string) => void;
  createdNodes?: {
    id: string;
    name: string;
    version: number;
    request: string;
  }[];
  externalNodeRequest?: string;
}) {
  const [prompt, setPrompt] = useState('');
  const [messages, setMessages] = useState<Message[]>([]);
  const [turnId, setTurnId] = useState<string>();
  const [questions, setQuestions] = useState<AgentChatReply['questions']>([]);
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const hasAnswers = questions.some((question) => answers[question.id]?.trim());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [proposal, setProposal] = useState<AgentApplicationPlan | null>(null);
  const [nodeRequestOverride, setNodeRequestOverride] = useState<{
    source: string | undefined;
    value: string | null;
  } | null>(null);
  const customNodeRequest =
    nodeRequestOverride !== null &&
    nodeRequestOverride.source === externalNodeRequest
      ? nodeRequestOverride.value
      : (externalNodeRequest ?? null);
  const resumeNodes =
    createdNodes?.filter((node) => node.request === customNodeRequest) ?? [];
  const request = useRef<AbortController | null>(null);
  const latest = useRef({ onApply, disabled });
  const log = useRef<HTMLDivElement>(null);
  useEffect(() => {
    latest.current = { onApply, disabled };
  }, [onApply, disabled]);
  useEffect(() => () => request.current?.abort(), []);
  useEffect(() => {
    log.current?.scrollTo({
      top: log.current.scrollHeight,
      behavior: 'smooth',
    });
  }, [messages, busy]);

  async function send(override?: string) {
    const text = (override ?? prompt).trim();
    const submittedAnswers = questions
      .filter((question) => answers[question.id]?.trim())
      .map((question) => ({
        question_id: question.id,
        answer: answers[question.id].trim(),
      }));
    if ((!text && !submittedAnswers.length) || disabled || request.current)
      return;
    const sentText = [
      text,
      ...questions
        .filter((q) => answers[q.id]?.trim())
        .map((q) => `${q.question}\n${answers[q.id].trim()}`),
    ]
      .filter(Boolean)
      .join('\n\n');
    const controller = new AbortController();
    request.current = controller;
    const expected = applicationContext(draft);
    setBusy(true);
    setError('');
    setProposal(null);
    setPrompt('');
    setMessages((current) => [
      ...current,
      { id: crypto.randomUUID(), role: 'user', text: sentText },
    ]);
    try {
      const config = await api<AgentConfig>(
        '/agent/config',
        'GET',
        undefined,
        controller.signal,
      );
      if (!config.configured)
        throw new Error(
          '請先到 Agent 頁面設定模型與 API 金鑰，再回來繼續對話。',
        );
      const body = new FormData();
      body.append(
        'prompt',
        `請只協助修改目前專案的 Application 應用畫布；保留未要求修改的節點與參數。若需求不清楚，先以 questions 提問；若確認缺少必要的自訂功能，提供 custom_node_request；條件完整且現有節點足夠時，才產生 application_recipe。使用者需求：\n${text}`,
      );
      body.append('answers', JSON.stringify(submittedAnswers));
      body.append('method', 'auto');
      body.append('project_id', draft.project_id);
      body.append('application_context', expected);
      body.append('expected_provider', 'gemini');
      body.append('expected_model', config.model);
      if (turnId) body.append('previous_turn_id', turnId);
      const reply = await api<AgentChatReply>(
        '/agent/chat',
        'POST',
        body,
        controller.signal,
      );
      if (controller.signal.aborted) return;
      setTurnId(reply.id);
      setQuestions(reply.questions);
      setAnswers({});
      setNodeRequestOverride({
        source: externalNodeRequest,
        value: reply.custom_node_request ?? null,
      });
      const plan = reply.questions.length ? null : reply.application_plan;
      let applied = false;
      if (plan) {
        applied =
          !latest.current.disabled && latest.current.onApply(plan, expected);
        if (!applied) setProposal(plan);
      }
      setMessages((current) => [
        ...current,
        {
          id: reply.id,
          role: 'assistant',
          text: reply.message,
          questions: reply.questions,
          notes: plan
            ? [
                applied
                  ? '已更新應用畫布，尚未保存流程版本。'
                  : '畫布已變更或暫時鎖定，建議尚未套用。',
                ...plan.warnings,
                ...plan.todos,
                ...(!plan.ready ? ['請補齊節點設定後再保存或執行。'] : []),
              ]
            : undefined,
        },
      ]);
    } catch (reason) {
      if (!controller.signal.aborted) {
        setError(errorText(reason));
        setPrompt(text);
      } else
        setMessages((current) => [
          ...current,
          {
            id: crypto.randomUUID(),
            role: 'assistant',
            text: '已停止這次請求，畫布未變更。',
          },
        ]);
    } finally {
      if (request.current === controller) {
        request.current = null;
        setBusy(false);
      }
    }
  }

  return (
    <section
      className="cf-application-chat agent-workbench agent-chat-shell"
      aria-label="應用流程 Agent 對話"
    >
      <div
        className="cf-application-chat-log"
        role="log"
        aria-live="polite"
        ref={log}
        hidden={!messages.length && !busy}
      >
        {messages.map((message) => (
          <article
            key={message.id}
            className={`agent-chat-message ${message.role}`}
          >
            <span className="agent-chat-speaker">
              {message.role === 'user' ? '你' : 'AI 檢測助理'}
            </span>
            <p>{message.text}</p>
            {message.id !== turnId &&
              message.questions?.map((question) => (
                <p key={question.id}>{question.question}</p>
              ))}
            {message.notes && (
              <ul>
                {message.notes.map((note, index) => (
                  <li key={index}>{note}</li>
                ))}
              </ul>
            )}
          </article>
        ))}
        {busy && (
          <output className="agent-chat-typing">AI 正在思考，請稍候…</output>
        )}
      </div>
      {!!questions.length && (
        <form
          className="agent-plan-details agent-questions"
          onSubmit={(event) => {
            event.preventDefault();
            void send();
          }}
        >
          <h3>請你補充確認</h3>
          {questions.map((question) => (
            <fieldset
              key={`${turnId}-${question.id}`}
              disabled={busy || disabled}
            >
              <legend>{question.question}</legend>
              {question.options.map((option, index) => (
                <label className="agent-question-option" key={index}>
                  <input
                    type="radio"
                    name={`application-question-${question.id}`}
                    checked={answers[question.id] === option}
                    onChange={() =>
                      setAnswers((current) => ({
                        ...current,
                        [question.id]: option,
                      }))
                    }
                  />
                  <span>{option}</span>
                </label>
              ))}
              <details
                className="agent-answer-extra"
                open={!question.options.length}
              >
                <summary>補充說明</summary>
                <label className="agent-question-custom">
                  你的回答或補充
                  <textarea
                    value={answers[question.id] ?? ''}
                    maxLength={600}
                    rows={2}
                    onChange={(event) =>
                      setAnswers((current) => ({
                        ...current,
                        [question.id]: event.target.value,
                      }))
                    }
                  />
                </label>
              </details>
            </fieldset>
          ))}
          <StudioButton
            type="submit"
            className="primary"
            disabled={busy || disabled || !hasAnswers}
          >
            <Send size={15} /> 送出回答
          </StudioButton>
        </form>
      )}
      {error && (
        <p className="cf-error" role="alert">
          {error}
        </p>
      )}
      {proposal && (
        <StudioButton
          type="button"
          disabled={disabled || busy}
          onClick={() => {
            if (onApply(proposal, applicationContext(draft))) {
              setProposal(null);
              setMessages((current) => [
                ...current,
                {
                  id: crypto.randomUUID(),
                  role: 'assistant',
                  text: '已將建議套用到畫布，尚未保存流程版本。',
                },
              ]);
            }
          }}
        >
          以這份建議取代目前畫布
        </StudioButton>
      )}
      {customNodeRequest && !resumeNodes.length && (
        <StudioButton
          type="button"
          disabled={disabled || busy}
          onClick={() => onCreateNode(customNodeRequest)}
        >
          讓 Agent 建立所需自訂節點
        </StudioButton>
      )}
      {!!resumeNodes.length && (
        <StudioButton
          type="button"
          disabled={disabled || busy}
          onClick={() =>
            void send(
              `已建立並保存自訂節點：${resumeNodes.map((node) => `「${node.name}」（definition_id=${node.id}, version=${node.version}）`).join('、')}。原始需求：${customNodeRequest}。請使用這些節點完成應用流程，並保留畫布上未要求修改的設定。`,
            )
          }
        >
          使用新節點完成流程
        </StudioButton>
      )}
      <form
        onSubmit={(event) => {
          event.preventDefault();
          void send();
        }}
      >
        <div
          className="agent-composer-field"
          data-thinking={busy}
          aria-busy={busy}
        >
          <textarea
            id="application-chat-prompt"
            aria-label="想如何修改應用流程？"
            value={prompt}
            onChange={(event) => setPrompt(event.target.value)}
            disabled={busy || disabled}
            maxLength={3500}
            rows={2}
            placeholder={busy ? 'AI 正在思考，請稍候…' : '輸入流程需求…'}
            onKeyDown={(event) => {
              if (
                event.key === 'Enter' &&
                !event.shiftKey &&
                !event.nativeEvent.isComposing
              ) {
                event.preventDefault();
                event.currentTarget.form?.requestSubmit();
              }
            }}
          />
        </div>
        <div className="cf-row cf-wrap">
          {busy ? (
            <StudioButton
              type="button"
              className="primary agent-generate is-loading"
              aria-label="停止生成"
              title="停止生成"
              onClick={() => request.current?.abort()}
            >
              <Square size={20} />
            </StudioButton>
          ) : (
            <StudioButton
              type="submit"
              className="primary agent-generate"
              aria-label="送出訊息"
              title="送出訊息"
              disabled={disabled || (!prompt.trim() && !hasAnswers)}
            >
              <Send size={22} />
            </StudioButton>
          )}
        </div>
      </form>
    </section>
  );
}
