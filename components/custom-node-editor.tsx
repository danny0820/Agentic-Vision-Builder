'use client';

import { useEffect, useRef, useState } from 'react';
import { Bot, Play, Save, X } from 'lucide-react';
import StudioButton from '@/components/studio-button';
import { api } from '@/lib/inspection';
import {
  errorText,
  isBundledDefinition,
  type AgentClarifyingQuestion,
  type AgentNodeReply,
  type CustomDefinition,
  type CustomTestResult,
  type JsonObject,
  type ParameterSchema,
  type Pipeline,
} from '@/lib/custom-flow';

const emptyDefinition: CustomDefinition = {
  name: '',
  description: '',
  code: 'def run(payload, state, params):\n    # 在這裡撰寫你的判斷；state 會保留到下一影格。\n    return {"outputs": {}, "state": state, "events": [], "metrics": {}}\n',
  params_schema: { type: 'object', properties: {} },
  input_schema: { type: 'object' },
  output_schema: { type: 'object' },
  initial_state: {},
  tests: [],
  origin: 'manual',
};

function objectJson(value: string, label: string): JsonObject {
  const parsed: unknown = JSON.parse(value);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed))
    throw new Error(`${label}必須是 JSON 物件。`);
  return parsed as JsonObject;
}

export default function CustomNodeEditor({
  projectId,
  initialDefinition,
  currentFlow,
  upstreamSample,
  initialAgentPrompt,
  onSaved,
  onCandidateBatchReplaced,
  onClose,
}: {
  projectId: string;
  initialDefinition?: CustomDefinition;
  currentFlow?: Pick<Pipeline, 'name' | 'nodes' | 'edges'>;
  upstreamSample?: JsonObject;
  initialAgentPrompt?: string;
  onSaved: (
    definition: CustomDefinition,
    mode: 'replace' | 'add',
    handoffComplete: boolean,
  ) => void;
  onCandidateBatchReplaced?: () => void;
  onClose: () => void;
}) {
  const initial = initialDefinition ?? emptyDefinition;
  const editorRef = useRef<HTMLElement>(null);
  const [definition, setDefinition] = useState(initial);
  const [latestVersions, setLatestVersions] = useState<Record<string, number>>(
    initial.id && initial.version ? { [initial.id]: initial.version } : {},
  );
  const [saveMode, setSaveMode] = useState<'replace' | 'add'>(
    initialDefinition ? 'replace' : 'add',
  );
  const [paramsSchema, setParamsSchema] = useState(
    JSON.stringify(initial.params_schema, null, 2),
  );
  const [inputSchema, setInputSchema] = useState(
    JSON.stringify(initial.input_schema ?? { type: 'object' }, null, 2),
  );
  const [outputSchema, setOutputSchema] = useState(
    JSON.stringify(initial.output_schema, null, 2),
  );
  const [initialState, setInitialState] = useState(
    JSON.stringify(initial.initial_state, null, 2),
  );
  const [tests, setTests] = useState(JSON.stringify(initial.tests, null, 2));
  const [testParams, setTestParams] = useState('{}');
  const [prompt, setPrompt] = useState(initialAgentPrompt ?? '');
  const [lastPrompt, setLastPrompt] = useState(initialAgentPrompt ?? '');
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [answerHistory, setAnswerHistory] = useState<
    { question: string; answer: string }[]
  >([]);
  const [sample, setSample] = useState(
    JSON.stringify(upstreamSample ?? {}, null, 2),
  );
  const [busy, setBusy] = useState<'agent' | 'test' | 'save' | null>(null);
  const [error, setError] = useState('');
  const [testResult, setTestResult] = useState<CustomTestResult | null>(null);
  const [agentReply, setAgentReply] = useState<AgentNodeReply | null>(null);
  const [selectedCandidateIndex, setSelectedCandidateIndex] = useState<
    number | null
  >(null);
  const [savedCandidateIndices, setSavedCandidateIndices] = useState<number[]>(
    [],
  );
  const [previousBatchSaved, setPreviousBatchSaved] = useState(false);
  const questions: AgentClarifyingQuestion[] = agentReply?.questions ?? [];
  const hasAnswers = questions.some((question) => answers[question.id]?.trim());
  const [runner, setRunner] = useState<{
    ready: boolean;
    detail: string;
  } | null>(null);

  useEffect(() => {
    editorRef.current?.scrollIntoView({ block: 'start' });
    const controller = new AbortController();
    void api<{ ready: boolean; detail: string }>(
      '/custom-nodes/runner',
      'GET',
      undefined,
      controller.signal,
    )
      .then(setRunner)
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(errorText(reason));
      });
    return () => controller.abort();
  }, []);

  function readDefinition(): CustomDefinition {
    const parsed: unknown = JSON.parse(tests);
    if (!Array.isArray(parsed)) throw new Error('測試案例必須是 JSON 陣列。');
    return {
      ...definition,
      code_hash: undefined,
      input_schema: objectJson(inputSchema, '輸入 schema') as ParameterSchema,
      params_schema: objectJson(paramsSchema, '參數 schema') as ParameterSchema,
      output_schema: objectJson(outputSchema, '輸出 schema') as ParameterSchema,
      initial_state: objectJson(initialState, '初始狀態'),
      tests: parsed as CustomDefinition['tests'],
    };
  }

  function choose(
    candidate: CustomDefinition,
    primary = true,
    candidateIndex: number | null = null,
  ) {
    const replace = Boolean(initialDefinition && primary);
    setSaveMode(replace ? 'replace' : 'add');
    setDefinition(
      replace
        ? {
            ...candidate,
            id: initialDefinition?.id,
            version: initialDefinition?.id
              ? (latestVersions[initialDefinition.id] ??
                initialDefinition.version)
              : undefined,
            provenance: initialDefinition?.provenance,
          }
        : {
            ...candidate,
            id: undefined,
            version: undefined,
            provenance: undefined,
          },
    );
    setParamsSchema(JSON.stringify(candidate.params_schema, null, 2));
    setInputSchema(
      JSON.stringify(candidate.input_schema ?? { type: 'object' }, null, 2),
    );
    setOutputSchema(JSON.stringify(candidate.output_schema, null, 2));
    setInitialState(JSON.stringify(candidate.initial_state, null, 2));
    setTests(JSON.stringify(candidate.tests, null, 2));
    setTestResult(null);
    setError('');
    setSelectedCandidateIndex(candidateIndex);
  }

  async function generate() {
    setBusy('agent');
    setError('');
    try {
      const submittedAnswers = questions
        .filter((question) => answers[question.id]?.trim())
        .map((question) => ({
          question_id: question.id,
          answer: answers[question.id].trim(),
        }));
      const answering = submittedAnswers.length > 0;
      const requestPrompt = prompt.trim() || lastPrompt;
      if (!requestPrompt) throw new Error('請先描述需要的節點功能。');
      const answerContext = answerHistory
        .map(({ question, answer }) => `${question}\n${answer}`)
        .join('\n\n')
        .slice(-6000);
      const fullPrompt = answerContext
        ? `${requestPrompt}\n\n先前已確認的需求：\n${answerContext}`
        : requestPrompt;
      if (fullPrompt.length > 12000)
        throw new Error('需求內容太長，請精簡後再請 Agent 建立節點。');
      const reply = await api<AgentNodeReply>(
        `/projects/${projectId}/custom-node-agent`,
        'POST',
        {
          prompt: fullPrompt,
          current_flow: currentFlow,
          upstream_sample: objectJson(sample, '上游資料'),
          previous_questions: answering ? questions : [],
          answers: submittedAnswers,
          definition:
            definition.name || definition.code !== emptyDefinition.code
              ? readDefinition()
              : undefined,
        },
      );
      if (!reply.passed && !reply.questions?.length) {
        setError(reply.error || '產生的節點尚未通過測試，請調整需求後重試。');
        return;
      }
      setLastPrompt(requestPrompt);
      if (savedCandidateIndices.length) {
        setPreviousBatchSaved(true);
        onCandidateBatchReplaced?.();
      }
      if (answering)
        setAnswerHistory((current) =>
          [
            ...current,
            ...questions
              .filter((question) => answers[question.id]?.trim())
              .map((question) => ({
                question: question.question,
                answer: answers[question.id].trim(),
              })),
          ].slice(-12),
        );
      setAnswers({});
      setAgentReply(reply);
      setSavedCandidateIndices([]);
      setSelectedCandidateIndex(null);
      if (reply.passed && !answering && reply.definitions[0])
        choose(reply.definitions[0], true, 0);
      if (reply.error) setError(reply.error);
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
    }
  }

  async function runTests() {
    setBusy('test');
    setError('');
    setTestResult(null);
    try {
      const draft = readDefinition();
      if (!draft.tests.length)
        throw new Error(
          '這個節點尚未有測試，請在上方描述需求，讓 Agent 建立測試。',
        );
      const response = await api<CustomTestResult>(
        '/custom-nodes/test',
        'POST',
        {
          definition: draft,
          params: objectJson(testParams, '測試參數'),
        },
      );
      setTestResult(response);
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
    }
  }

  async function save() {
    setBusy('save');
    setError('');
    try {
      const draft = readDefinition();
      if (draft.origin === 'agent') {
        if (!draft.tests.length)
          throw new Error('Agent 節點必須先有測試案例，才能保存。');
        const verified = await api<CustomTestResult>(
          '/custom-nodes/test',
          'POST',
          {
            definition: draft,
            params: objectJson(testParams, '測試參數'),
          },
        );
        setTestResult(verified);
        if (!verified.passed)
          throw new Error(
            verified.error || 'Agent 節點測試未通過，請修正後再保存。',
          );
      }
      const bundled = isBundledDefinition(draft);
      const toSave = bundled
        ? {
            ...draft,
            id: undefined,
            version: undefined,
            provenance: undefined,
          }
        : draft;
      const path = toSave.id
        ? `/custom-nodes/${draft.id}/versions`
        : '/custom-nodes';
      const saved = await api<CustomDefinition>(path, 'POST', {
        ...toSave,
        base_version: toSave.version,
      });
      setDefinition(saved);
      if (saved.id && saved.version)
        setLatestVersions((current) => ({
          ...current,
          [saved.id!]: saved.version!,
        }));
      const candidates = agentReply?.passed ? agentReply.definitions : [];
      const savedNow =
        selectedCandidateIndex === null
          ? savedCandidateIndices
          : [...savedCandidateIndices, selectedCandidateIndex];
      const remaining = candidates
        .map((_, index) => index)
        .filter((index) => !savedNow.includes(index));
      setSavedCandidateIndices(savedNow);
      onSaved(
        saved,
        saveMode,
        Boolean(initialAgentPrompt) && remaining.length === 0,
      );
      if (remaining.length && candidates[remaining[0]])
        choose(candidates[remaining[0]], remaining[0] === 0, remaining[0]);
      else setSelectedCandidateIndex(null);
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setBusy(null);
    }
  }

  return (
    <section
      ref={editorRef}
      className="cf-editor"
      aria-label="自訂功能節點編輯器"
    >
      <header className="cf-row cf-between">
        <div>
          <h3>
            <Bot size={18} /> 自訂功能節點
          </h3>
          <p>用文字描述需要的功能，讓 Agent 建立並測試，保存後即可加入流程。</p>
        </div>
        <button
          type="button"
          className="cf-icon-button"
          onClick={onClose}
          disabled={busy !== null}
          aria-label="關閉自訂節點編輯器"
        >
          <X size={18} />
        </button>
      </header>
      <div className="cf-agent-box">
        <label htmlFor="custom-agent-prompt">
          <Bot size={16} /> 讓 Agent 協助建立或修改節點
        </label>
        <textarea
          id="custom-agent-prompt"
          value={prompt}
          onChange={(event) => setPrompt(event.target.value)}
          placeholder="例如：產品從左往右通過計數線時加 1，同一件產品不要重複計算，並顯示各類產品的累計數量。"
          rows={3}
          disabled={busy !== null}
        />
        <p className="cf-hint">
          目前流程與可用的試跑資料會自動提供給 Agent，建立後會自動測試。
        </p>
        {!questions.length && (
          <StudioButton
            type="button"
            onClick={() => void generate()}
            busy={busy === 'agent'}
            disabled={busy !== null || !prompt.trim()}
          >
            <Bot size={15} />{' '}
            {busy === 'agent' ? '正在建立並測試…' : '建立／修改功能'}
          </StudioButton>
        )}
        {agentReply && (
          <div className="cf-agent-reply">
            <p>{agentReply.explanation}</p>
            {previousBatchSaved && (
              <p className="cf-warning">
                上一批已保存的節點仍留在畫布。這次交接只會使用新產生並保存的節點，請檢查畫布是否需要移除舊節點。
              </p>
            )}
            <small>
              {agentReply.provider} · {agentReply.model} ·{' '}
              {questions.length
                ? '等待你補充需求'
                : agentReply.passed
                  ? '生成後測試通過'
                  : '尚未通過測試，可以補充需求後請 Agent 修改'}
            </small>
            {!!questions.length && (
              <div className="cf-fields">
                {questions.map((question) => (
                  <fieldset key={question.id} disabled={busy !== null}>
                    <legend>{question.question}</legend>
                    <div className="cf-row cf-wrap">
                      {question.options.map((option) => (
                        <button
                          type="button"
                          key={option}
                          className={
                            answers[question.id] === option ? 'primary' : ''
                          }
                          aria-pressed={answers[question.id] === option}
                          onClick={() =>
                            setAnswers((current) => ({
                              ...current,
                              [question.id]: option,
                            }))
                          }
                        >
                          {option}
                        </button>
                      ))}
                    </div>
                    <label>
                      其他說明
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
                  </fieldset>
                ))}
                <StudioButton
                  type="button"
                  className="primary"
                  onClick={() => void generate()}
                  busy={busy === 'agent'}
                  disabled={busy !== null || !hasAnswers}
                >
                  <Bot size={15} /> 送出回答並繼續
                </StudioButton>
              </div>
            )}
            {agentReply.passed && !!agentReply.definitions.length && (
              <>
                {agentReply.definitions.length > 1 && (
                  <p>
                    已保存 {savedCandidateIndices.length}／
                    {agentReply.definitions.length} 個節點
                  </p>
                )}
                <div className="cf-row cf-wrap">
                  {agentReply.definitions.map((candidate, index) => (
                    <button
                      type="button"
                      key={index}
                      disabled={savedCandidateIndices.includes(index)}
                      aria-pressed={selectedCandidateIndex === index}
                      onClick={() => choose(candidate, index === 0, index)}
                    >
                      {savedCandidateIndices.includes(index) ? '已保存：' : ''}
                      {candidate.name || `節點 ${index + 1}`}
                    </button>
                  ))}
                </div>
              </>
            )}
            {!!agentReply.tests.length && (
              <details>
                <summary>測試詳細資料（進階）</summary>
                <pre>{JSON.stringify(agentReply.tests, null, 2)}</pre>
              </details>
            )}
            {!agentReply.passed &&
              Boolean(
                agentReply.drafts?.length || agentReply.diagnostics?.length,
              ) && (
                <details>
                  <summary>修正紀錄（進階）</summary>
                  <pre>
                    {JSON.stringify(
                      {
                        drafts: agentReply.drafts,
                        diagnostics: agentReply.diagnostics,
                        attempts: agentReply.attempts,
                      },
                      null,
                      2,
                    )}
                  </pre>
                </details>
              )}
            {agentReply.passed && (
              <small>可逐一選擇並保存各節點；加入畫布後由你決定連線。</small>
            )}
          </div>
        )}
      </div>
      <fieldset
        disabled={busy !== null}
        className="cf-fields"
        onChange={() => setTestResult(null)}
      >
        <label>
          節點名稱
          <input
            value={definition.name}
            onChange={(event) =>
              setDefinition({ ...definition, name: event.target.value })
            }
            placeholder="輸入節點名稱"
          />
        </label>
        <label>
          功能說明
          <input
            value={definition.description}
            onChange={(event) =>
              setDefinition({ ...definition, description: event.target.value })
            }
          />
        </label>
        <details className="cf-advanced-editor">
          <summary>進階編輯（程式與資料）</summary>
          <p className="cf-hint">
            一般使用不需修改此區。你也可以在上方描述需求，請 Agent 協助調整。
          </p>
          <label>
            Python 程式
            <textarea
              className="cf-code cf-source"
              value={definition.code}
              onChange={(event) => {
                setDefinition({ ...definition, code: event.target.value });
                setTestResult(null);
              }}
              spellCheck={false}
              rows={14}
            />
          </label>
          <p className="cf-hint">
            <code>run(payload, state, params)</code> 回傳{' '}
            <code>outputs、state、events、metrics</code>。state
            每個執行工作、每個節點獨立；events 僅代表當次影格；metrics
            是累積結果的快照。
          </p>
          <details>
            <summary>輸入、參數與輸出 schema、初始狀態</summary>
            <label>
              輸入 payload schema
              <textarea
                className="cf-code"
                value={inputSchema}
                onChange={(event) => setInputSchema(event.target.value)}
                rows={5}
              />
            </label>
            <label>
              參數 schema（JSON Schema；line 支援畫線）
              <textarea
                className="cf-code"
                value={paramsSchema}
                onChange={(event) => setParamsSchema(event.target.value)}
                rows={8}
              />
            </label>
            <label>
              輸出 schema
              <textarea
                className="cf-code"
                value={outputSchema}
                onChange={(event) => setOutputSchema(event.target.value)}
                rows={5}
              />
            </label>
            <label>
              初始狀態
              <textarea
                className="cf-code"
                value={initialState}
                onChange={(event) => setInitialState(event.target.value)}
                rows={4}
              />
            </label>
          </details>
          <details>
            <summary>連續影格測試</summary>
            <p className="cf-hint">
              每筆使用{' '}
              {`{"payload": {...}, "expected": {"outputs": {...}, "events": [...], "metrics": {...}}}`}
              ；expected 可只指定需要核對的欄位。案例依序執行並保留 state。
            </p>
            <label>
              測試案例 JSON
              <textarea
                className="cf-code"
                value={tests}
                onChange={(event) => {
                  setTests(event.target.value);
                  setTestResult(null);
                }}
                rows={7}
              />
            </label>
            <label>
              測試用參數 JSON
              <textarea
                className="cf-code"
                value={testParams}
                onChange={(event) => setTestParams(event.target.value)}
                rows={3}
              />
            </label>
          </details>
          <details>
            <summary>提供其他試跑資料</summary>
            <textarea
              aria-label="Agent 上游資料範例"
              className="cf-code"
              value={sample}
              onChange={(event) => setSample(event.target.value)}
              rows={5}
            />
          </details>
        </details>
      </fieldset>
      {runner && (
        <p className={runner.ready ? 'cf-hint' : 'cf-warning'}>
          {runner.ready
            ? '節點執行環境已就緒'
            : '節點執行環境尚未就緒，請聯絡系統管理員。'}
        </p>
      )}
      {testResult && (
        <output className={testResult.passed ? 'cf-success' : 'cf-error'}>
          <strong>{testResult.passed ? '測試通過' : '測試未通過'}</strong> ·{' '}
          {testResult.elapsed_ms?.toFixed(1) ?? '—'} ms
          {testResult.error && <p>{testResult.error}</p>}
          <details>
            <summary>測試詳細資料（進階）</summary>
            <pre>{JSON.stringify(testResult.results, null, 2)}</pre>
          </details>
        </output>
      )}
      {error && (
        <p className="cf-error" role="alert">
          {error}
        </p>
      )}
      <footer className="cf-row cf-wrap">
        {initialDefinition && (
          <label>
            保存後動作
            <select
              value={saveMode}
              onChange={(event) =>
                setSaveMode(event.target.value as 'replace' | 'add')
              }
              disabled={busy !== null}
            >
              <option value="replace">更新目前畫布節點</option>
              <option value="add">加入另一個節點</option>
            </select>
          </label>
        )}
        <StudioButton
          type="button"
          onClick={() => void runTests()}
          busy={busy === 'test'}
          disabled={busy !== null || runner?.ready === false}
        >
          <Play size={15} /> 重新測試功能
        </StudioButton>
        <StudioButton
          type="button"
          className="primary"
          onClick={() => void save()}
          busy={busy === 'save'}
          disabled={
            busy !== null ||
            !definition.name.trim() ||
            (Boolean(initialAgentPrompt) &&
              (questions.length > 0 ||
                (agentReply?.passed &&
                  agentReply.definitions.length > 0 &&
                  selectedCandidateIndex === null)))
          }
        >
          <Save size={15} /> 保存
          {isBundledDefinition(definition)
            ? '節點副本'
            : definition.id
              ? '新版本'
              : '節點'}
          {saveMode === 'replace' ? '並更新目前節點' : '並加入畫布'}
        </StudioButton>
      </footer>
    </section>
  );
}
