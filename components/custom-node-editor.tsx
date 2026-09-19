'use client';

import { useEffect, useRef, useState } from 'react';
import { Bot, Code2, Play, Save, X } from 'lucide-react';
import StudioButton from '@/components/studio-button';
import { api } from '@/lib/inspection';
import {
  errorText,
  type AgentNodeReply,
  type AgentRequiredCheck,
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
  onSaved,
  onClose,
}: {
  projectId: string;
  initialDefinition?: CustomDefinition;
  currentFlow?: Pick<Pipeline, 'name' | 'nodes' | 'edges'>;
  upstreamSample?: JsonObject;
  onSaved: (definition: CustomDefinition, mode: 'replace' | 'add') => void;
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
  const [prompt, setPrompt] = useState('');
  const [requiredChecks, setRequiredChecks] = useState<AgentRequiredCheck[]>(
    [],
  );
  const [sample, setSample] = useState(
    JSON.stringify(upstreamSample ?? {}, null, 2),
  );
  const [busy, setBusy] = useState<'agent' | 'test' | 'save' | null>(null);
  const [error, setError] = useState('');
  const [testResult, setTestResult] = useState<CustomTestResult | null>(null);
  const [agentReply, setAgentReply] = useState<AgentNodeReply | null>(null);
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

  function choose(candidate: CustomDefinition, primary = true) {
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
          }
        : candidate,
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
  }

  async function generate() {
    setBusy('agent');
    setError('');
    try {
      const reply = await api<AgentNodeReply>(
        `/projects/${projectId}/custom-node-agent`,
        'POST',
        {
          prompt,
          required_checks: requiredChecks,
          current_flow: currentFlow,
          upstream_sample: objectJson(sample, '上游資料'),
          definition:
            definition.name || definition.code !== emptyDefinition.code
              ? readDefinition()
              : undefined,
        },
      );
      setAgentReply(reply);
      if (reply.definitions[0]) choose(reply.definitions[0]);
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
      if (!draft.tests.length) throw new Error('請先提供至少一筆測試案例。');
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
      const path = draft.id
        ? `/custom-nodes/${draft.id}/versions`
        : '/custom-nodes';
      const saved = await api<CustomDefinition>(path, 'POST', {
        ...draft,
        base_version: draft.version,
      });
      setDefinition(saved);
      if (saved.id && saved.version)
        setLatestVersions((current) => ({
          ...current,
          [saved.id!]: saved.version!,
        }));
      onSaved(saved, saveMode);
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
      aria-label="自訂 Python 節點編輯器"
    >
      <header className="cf-row cf-between">
        <div>
          <h3>
            <Code2 size={18} /> 自訂 Python 節點
          </h3>
          <p>自行撰寫或請 Agent 產生程式，保存後加入畫布拉線使用。</p>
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
          placeholder="描述上游資料、你要的判斷、應保留的狀態與輸出。Agent 會產生可編輯的 Python 程式。"
          rows={3}
          disabled={busy !== null}
        />
        <details>
          <summary>提供上游輸出範例（JSON）</summary>
          <textarea
            aria-label="Agent 上游資料範例"
            className="cf-code"
            value={sample}
            onChange={(event) => setSample(event.target.value)}
            rows={5}
          />
        </details>
        <details>
          <summary>指定獨立驗收項目（選填）</summary>
          <p className="cf-hint">
            選擇需要額外驗證的行為；Agent
            仍會依需求撰寫程式。未選擇時可建立一般自訂邏輯。
          </p>
          <fieldset className="cf-required-checks" disabled={busy !== null}>
            <legend className="sr-only">Agent 獨立驗收項目</legend>
            {(
              [
                ['crossing', '跨線事件判斷'],
                ['count', '去重產品計數'],
                ['classification', '產品分類決策'],
              ] as const
            ).map(([value, label]) => (
              <label key={value}>
                <input
                  type="checkbox"
                  checked={requiredChecks.includes(value)}
                  onChange={(event) =>
                    setRequiredChecks((current) =>
                      event.target.checked
                        ? [...current, value]
                        : current.filter((item) => item !== value),
                    )
                  }
                />
                {label}
              </label>
            ))}
          </fieldset>
        </details>
        <StudioButton
          type="button"
          onClick={() => void generate()}
          busy={busy === 'agent'}
          disabled={busy !== null || !prompt.trim()}
        >
          <Bot size={15} /> 產生／修改程式
        </StudioButton>
        {agentReply && (
          <div className="cf-agent-reply">
            <p>{agentReply.explanation}</p>
            <small>
              {agentReply.provider} · {agentReply.model} ·{' '}
              {agentReply.passed
                ? '生成後測試通過'
                : '測試尚未通過，請檢查結果'}
            </small>
            <div className="cf-row cf-wrap">
              {agentReply.definitions.map((candidate, index) => (
                <button
                  type="button"
                  key={index}
                  onClick={() => choose(candidate, index === 0)}
                >
                  {candidate.name || `節點 ${index + 1}`}
                </button>
              ))}
            </div>
            <details>
              <summary>查看 Agent 測試結果</summary>
              <pre>{JSON.stringify(agentReply.tests, null, 2)}</pre>
            </details>
            {!agentReply.passed &&
              Boolean(
                agentReply.drafts?.length || agentReply.diagnostics?.length,
              ) && (
                <details>
                  <summary>查看保留的草稿與修正紀錄</summary>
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
            <small>可逐一選擇並保存各節點；加入畫布後由你決定連線。</small>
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
        <details open>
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
      </fieldset>
      {runner && (
        <p className={runner.ready ? 'cf-hint' : 'cf-warning'}>
          {runner.ready ? '隔離執行器已就緒' : '隔離執行器尚未就緒'}：
          {runner.detail}
        </p>
      )}
      {testResult && (
        <output className={testResult.passed ? 'cf-success' : 'cf-error'}>
          <strong>{testResult.passed ? '測試通過' : '測試未通過'}</strong> ·{' '}
          {testResult.elapsed_ms?.toFixed(1) ?? '—'} ms
          {testResult.error && <p>{testResult.error}</p>}
          <details open>
            <summary>逐筆輸出</summary>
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
          <Play size={15} /> 執行測試
        </StudioButton>
        <StudioButton
          type="button"
          className="primary"
          onClick={() => void save()}
          busy={busy === 'save'}
          disabled={busy !== null || !definition.name.trim()}
        >
          <Save size={15} /> 保存{definition.id ? '新版本' : '節點'}
          {saveMode === 'replace' ? '並更新目前節點' : '並加入畫布'}
        </StudioButton>
      </footer>
    </section>
  );
}
