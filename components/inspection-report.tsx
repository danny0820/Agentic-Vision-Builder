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
  const classCounts = new Map<string, number>();
  if (job.method === 'classifier') {
    for (const result of report?.results || []) {
      if (result.error || !result.predicted_class) continue;
      classCounts.set(
        result.predicted_class,
        (classCounts.get(result.predicted_class) || 0) + 1,
      );
    }
  }
  return (
    <section
      className="inspection-report"
      aria-label="獨立檢測評估"
      data-agent-anchor="results.report"
    >
      <h3>
        {job.method === 'classifier'
          ? '分類統計'
          : job.method === 'detector'
            ? '物件偵測統計'
            : '固定版本的檢測統計'}
      </h3>
      {current?.error ? (
        <p className="notice">目前無法重新評估：{current.error}</p>
      ) : !report ? (
        <output>正在讀取評估…</output>
      ) : (
        <>
          <div className="dataset-counts">
            {job.method === 'classifier' ? (
              [...classCounts].map(([name, count]) => (
                <span key={name}>
                  <strong>{count}</strong>
                  {name}
                </span>
              ))
            ) : job.method === 'detector' ? (
              <span>
                <strong>
                  {report.results.reduce(
                    (total, result) =>
                      total +
                      (result.error ? 0 : result.detections?.length || 0),
                    0,
                  )}
                </strong>
                偵測物件
              </span>
            ) : (
              <>
                <span>
                  <strong>
                    {
                      report.results.filter(
                        (result) => result.decision === 'OK',
                      ).length
                    }
                  </strong>
                  判定 OK
                </span>
                <span>
                  <strong>
                    {
                      report.results.filter(
                        (result) => result.decision === 'NG',
                      ).length
                    }
                  </strong>
                  判定 NG
                </span>
                <span>
                  <strong>{report.counts.unknown}</strong>無法判定
                </span>
              </>
            )}
            <span>
              <strong>
                {report.results.filter((result) => result.error).length}
              </strong>
              執行失敗
            </span>
          </div>
        </>
      )}
    </section>
  );
}
