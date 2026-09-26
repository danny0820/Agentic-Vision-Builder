'use client';

import { useEffect, useState } from 'react';
import {
  CheckCircle2,
  LoaderCircle,
  Play,
  Square,
  ArrowRight,
  AlertCircle,
} from 'lucide-react';
import { api } from '@/lib/inspection';
import type {
  AgentActionProposal,
  AgentCapabilities,
  AgentTask,
  ResultContext,
  ResultExplanation,
  ResultSource,
} from '@/lib/agent';
import StudioButton from '@/components/studio-button';
import './agent-task-card.css';

const labels: Record<AgentTask['status'], string> = {
  pending: '等待啟動',
  running: '執行中',
  completed: '已完成',
  failed: '失敗',
  cancelled: '已取消',
  interrupted: '已中斷',
};
function facts(
  value: Record<string, unknown>,
  prefix = '',
): [string, string][] {
  const names: Record<string, string> = {
    quality_labeled: '品質標註數',
    classification_labeled: '分類標註數',
    detection_reviewed: '偵測已審核數',
    quality_fraction: '品質標註比例',
    quality_evaluated: '品質評估數',
    quality_evaluation_fraction: '品質評估涵蓋率',
    evaluated: '評估數量',
    labeled: '有標註數量',
    coverage: '評估涵蓋率',
    accuracy: '準確率',
    precision: '精確率',
    recall: '召回率',
    false_positive_rate: '誤報率',
    false_negative_rate: '漏報率',
    normal: '正常真值數',
    defect: '異常真值數',
    predicted_normal: '判定正常數',
    predicted_defect: '判定異常數',
    false_positive: '誤報數',
    missed: '漏報數',
    unknown: '無法判定數',
    unscored: '僅辨識數',
    unlabeled: '未標註數',
    unavailable: '無法評估數',
    reviewed_images: '已審核圖片數',
    evaluated_images: '評估圖片數',
    failed_images: '失敗圖片數',
    invalid_or_missing_outputs: '無效或缺少輸出數',
    true_positive: '正確辨識數',
    false_negative: '漏判數',
    processed_frames: '已處理影格',
    captured_frames: '取得影格',
    dropped_frames: '丟棄影格',
    map50: '偵測平均精確度（IoU 0.50）',
    map50_95: '偵測平均精確度（IoU 0.50–0.95）',
    image_auroc: '影像區分能力（AUROC）',
  };
  const ratios = new Set([
    'quality_fraction',
    'quality_evaluation_fraction',
    'coverage',
    'accuracy',
    'precision',
    'recall',
    'false_positive_rate',
    'false_negative_rate',
    'map50',
    'map50_95',
  ]);
  return Object.entries(value).flatMap(([name, item]) => {
    if (
      (name === 'classification' || name === 'detection') &&
      item &&
      typeof item === 'object' &&
      !Array.isArray(item)
    ) {
      return facts(
        item as Record<string, unknown>,
        name === 'classification' ? '分類' : '偵測',
      );
    }
    if (!(name in names) || typeof item !== 'number' || !Number.isFinite(item))
      return [];
    const label = prefix ? prefix + ' · ' + names[name] : names[name];
    const formatted = ratios.has(name)
      ? (item * 100).toFixed(1) + '%'
      : name === 'image_auroc'
        ? item.toFixed(3)
        : String(item);
    return [[label, formatted] as [string, string]];
  });
}
export function AgentResultFacts({
  result,
  explanation,
}: {
  result: ResultContext;
  explanation?: ResultExplanation;
}) {
  const evidence = new Set(result.evidence.map((item) => item.id));
  return (
    <section className="agent-result-facts" aria-label="系統驗證結果">
      <h4>系統驗證結果</h4>
      <p>{result.summary}</p>
      <dl>
        <div>
          <dt>已處理</dt>
          <dd>{result.processed}</dd>
        </div>
        <div>
          <dt>失敗</dt>
          <dd>{result.failed ?? '未記錄'}</dd>
        </div>
        {facts(result.label_coverage).map(([key, value]) => (
          <div key={key}>
            <dt>{key}</dt>
            <dd>{value}</dd>
          </div>
        ))}
        {facts(result.counts).map(([key, value]) => (
          <div key={key}>
            <dt>{key}</dt>
            <dd>{value}</dd>
          </div>
        ))}
        {facts(result.metrics).map(([key, value]) => (
          <div key={key}>
            <dt>{key}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      {result.limitations.length > 0 && (
        <ul>
          {result.limitations.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      )}
      {explanation &&
        (['explanation', 'hypotheses', 'next_steps'] as const).map((kind) => {
          const items = explanation[kind].filter(
            (item) =>
              item.evidence_ids.length > 0 &&
              item.evidence_ids.every((id) => evidence.has(id)),
          );
          return (
            items.length > 0 && (
              <div key={kind}>
                <strong>
                  {
                    {
                      explanation: '結果說明',
                      hypotheses: '待驗證推測',
                      next_steps: '建議下一步',
                    }[kind]
                  }
                </strong>
                <ul>
                  {items.map((item) => (
                    <li key={item.text}>{item.text}</li>
                  ))}
                </ul>
              </div>
            )
          );
        })}
      <details>
        <summary>詳細數據</summary>
        <pre>
          {JSON.stringify(
            {
              source: result.source,
              label_coverage: result.label_coverage,
              counts: result.counts,
              metrics: result.metrics,
              evidence: result.evidence,
            },
            null,
            2,
          )}
        </pre>
      </details>
    </section>
  );
}

export default function AgentTaskCard({
  proposal,
  task,
  submitting,
  error,
  capabilities,
  onSubmit,
  onCancel,
  onOpenWorkspace,
  onExplain,
}: {
  proposal?: AgentActionProposal;
  task?: AgentTask;
  submitting?: boolean;
  error?: string;
  capabilities?: AgentCapabilities | null;
  onSubmit?: () => void;
  onCancel: (task: AgentTask) => void;
  onOpenWorkspace: (task: AgentTask) => void;
  onExplain?: (source: ResultSource) => void;
}) {
  const [result, setResult] = useState<ResultContext | null>(null);
  const [resultError, setResultError] = useState('');
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!proposal) return;
    const expiry =
      typeof proposal.expires_at === 'number'
        ? proposal.expires_at * 1000
        : Date.parse(proposal.expires_at);
    const timer = setTimeout(
      () => setNow(Date.now()),
      Math.max(0, expiry - Date.now()) + 20,
    );
    return () => clearTimeout(timer);
  }, [proposal]);
  const active = task?.status === 'pending' || task?.status === 'running';
  const source = task?.result_source;
  useEffect(() => {
    if (!source || task?.status !== 'completed') return;
    const controller = new AbortController();
    void api<ResultContext>(
      `/projects/${source.project_id}/agent/results/${source.kind}/${source.resource_id}`,
      'GET',
      undefined,
      controller.signal,
    )
      .then((next) => {
        if (!controller.signal.aborted) setResult(next);
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted)
          setResultError(
            reason instanceof Error ? reason.message : '結果摘要暫時無法取得',
          );
      });
    return () => controller.abort();
  }, [source, task?.status]);
  const action = task ?? proposal;
  if (!action) return null;
  const args = action.args;
  const enabled = capabilities?.execution_enabled === true;
  const expiry = proposal
    ? typeof proposal.expires_at === 'number'
      ? proposal.expires_at * 1000
      : Date.parse(proposal.expires_at)
    : Infinity;
  const expired = expiry <= now;
  return (
    <section className="agent-task-card" aria-label="Agent 測試任務">
      <header>
        {active ? (
          <LoaderCircle size={16} className="agent-activity-spinner" />
        ) : task?.status === 'completed' ? (
          <CheckCircle2 size={16} />
        ) : (
          <Play size={16} />
        )}
        <strong>
          {action.summary ||
            (action.operation === 'run_images'
              ? '使用保存版本測試圖片'
              : '使用保存應用測試影片')}
        </strong>
        <span>{task ? labels[task.status] : '待提交'}</span>
      </header>
      {args.image_ids && <p>圖片來源：{args.image_ids.length} 張</p>}
      <details>
        <summary>來源識別碼</summary>
        <dl>
          {args.version_id && (
            <div>
              <dt>保存版本</dt>
              <dd>{args.version_id}</dd>
            </div>
          )}
          {args.pipeline_id && (
            <div>
              <dt>保存應用</dt>
              <dd>{args.pipeline_id}</dd>
            </div>
          )}
          {args.video_id && (
            <div>
              <dt>影片來源</dt>
              <dd>{args.video_id}</dd>
            </div>
          )}
          {args.image_ids && (
            <div>
              <dt>圖片</dt>
              <dd>{args.image_ids.join('、')}</dd>
            </div>
          )}
          {task?.job_id && (
            <div>
              <dt>圖片工作</dt>
              <dd>{task.job_id}</dd>
            </div>
          )}
          {task?.session_id && (
            <div>
              <dt>影片工作</dt>
              <dd>{task.session_id}</dd>
            </div>
          )}
        </dl>
      </details>
      {task?.stage && (
        <p>
          {(
            {
              pending: '等待啟動',
              running: '執行中',
              completed: '已完成',
              failed: '失敗',
              interrupted: '已中斷',
              cancelled: '已取消',
            } as Record<string, string>
          )[task.stage] ?? task.stage}
          {typeof task.progress === 'number'
            ? ` · ${task.progress}${task.total ? ` / ${task.total}` : ''}`
            : ''}
        </p>
      )}
      {(error || task?.error) && (
        <p role="alert" className="agent-error">
          <AlertCircle size={14} />
          {error || task?.error}
        </p>
      )}
      {!task && !enabled && (
        <p className="agent-task-note">
          {capabilities?.reason ||
            proposal?.disabled_reason ||
            '模型能力驗證尚未通過，目前只提供可檢查的建議。'}
        </p>
      )}
      {!task && expired && (
        <p className="agent-task-note">
          建議已過期，請重新詢問以取得最新狀態。
        </p>
      )}
      {task?.status === 'interrupted' && (
        <p className="agent-task-note">
          工作狀態無法安全恢復，系統不會自動重新執行。請到完整工作區核對。
        </p>
      )}
      <div className="agent-task-actions">
        {!task && (
          <StudioButton
            type="button"
            className="primary"
            disabled={!enabled || expired || submitting}
            busy={submitting}
            onClick={onSubmit}
          >
            執行此測試
          </StudioButton>
        )}
        {task && active && (
          <StudioButton
            type="button"
            className="secondary"
            disabled={task.cancel_requested}
            onClick={() => onCancel(task)}
          >
            <Square size={13} />
            {task.cancel_requested ? '取消處理中' : '取消此任務'}
          </StudioButton>
        )}
        {task && (
          <StudioButton
            type="button"
            className="secondary"
            onClick={() => onOpenWorkspace(task)}
          >
            前往完整功能
            <ArrowRight size={14} />
          </StudioButton>
        )}
        {task?.status === 'completed' && source && onExplain && (
          <StudioButton
            type="button"
            className="secondary"
            onClick={() => onExplain(source)}
          >
            解讀此結果
          </StudioButton>
        )}
      </div>
      {result && <AgentResultFacts result={result} />}
      {resultError && <p className="agent-task-note">{resultError}</p>}
    </section>
  );
}
