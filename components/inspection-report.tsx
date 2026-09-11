'use client';
import { useEffect, useState } from 'react';
import {
  api,
  type Job,
  type InspectionVersion,
  type Report,
} from '@/lib/inspection';

/** Evaluation uses the job's published version, never draft controls. */
export default function InspectionReport({
  job,
  versions,
}: {
  job: Job;
  versions: InspectionVersion[];
}) {
  const version = versions.find((v) => v.id === job.version_id);
  const [evaluation, setEvaluation] = useState<{
    id: string;
    report?: Report;
    error?: string;
  } | null>(null);
  const rules = version ? JSON.stringify(version.rules) : null;
  const ready = job.status === 'completed' && job.split !== 'preview';
  useEffect(() => {
    if (!ready || !rules) return;
    const controller = new AbortController();
    void api<Report>(
      `/jobs/${job.id}/evaluate`,
      'POST',
      JSON.parse(rules),
      controller.signal,
    )
      .then((report) => {
        if (!controller.signal.aborted) setEvaluation({ id: job.id, report });
      })
      .catch((error) => {
        if (!controller.signal.aborted)
          setEvaluation({
            id: job.id,
            error: error instanceof Error ? error.message : String(error),
          });
      });
    return () => controller.abort();
  }, [job.id, ready, rules]);
  if (!ready || !rules) return null;
  const current = evaluation?.id === job.id ? evaluation : null;
  const report = current?.report;
  return (
    <section className="inspection-report" aria-label="獨立檢測評估">
      <h3>固定版本的檢測評估</h3>
      {current?.error ? (
        <p className="notice">
          目前無法重新評估：{current.error}。下方仍保留原工作結果。
        </p>
      ) : !report ? (
        <output>正在讀取評估…</output>
      ) : (
        <>
          <div className="dataset-counts">
            <span>
              <strong>
                {report.counts.false_positive} / {report.counts.normal}
              </strong>
              正常品誤判
            </span>
            <span>
              <strong>
                {report.counts.missed} / {report.counts.defect}
              </strong>
              瑕疵漏檢
            </span>
            <span>
              <strong>{report.counts.unknown}</strong>無法判定
            </span>
            <span>
              <strong>{report.counts.unlabeled}</strong>未標品質答案
            </span>
          </div>
          {report.metrics && (
            <details>
              <summary>品質、分類或偵測指標</summary>
              <pre className="metadata-json">
                {JSON.stringify(report.metrics, null, 2)}
              </pre>
            </details>
          )}
        </>
      )}
    </section>
  );
}
