'use client';
import { Progress } from '@/components/ui/progress';
import type { Job } from '@/lib/inspection';

const stageLabels: Record<string, string> = {
  queued: '等待工作開始',
  prepare: '準備訓練資料',
  load_model: '載入特徵模型',
  features: '擷取正常特徵',
  projection: '投影正常特徵',
  coreset_init: '初始化抽樣距離',
  coreset: '選取代表性特徵',
  save_bank: '保存記憶庫',
  save_model: '保存模型',
  training: '模型訓練',
  train: '模型訓練',
  validation: '驗證模型',
  inference: '執行檢測',
  cleanup_required: '等待子程序回收',
};

export default function JobActivity({ job }: { job: Job }) {
  const active = ['queued', 'running'].includes(job.status);
  const status = active
    ? job.cancel_requested
      ? '正在取消'
      : stageLabels[job.stage || 'queued'] || '執行中'
    : job.status === 'completed'
      ? '已完成'
      : job.status === 'cancelled'
        ? '已取消'
        : '執行失敗';
  const progress =
    job.total > 0
      ? Math.min(100, Math.max(0, (job.progress / job.total) * 100))
      : null;
  return (
    <div className="job-activity">
      <div className="job-progress-label">
        <output aria-live="polite">{status}</output>
        {progress !== null && (
          <span>
            {job.progress} / {job.total} · {Math.floor(progress)}%
          </span>
        )}
      </div>
      <Progress
        value={progress ?? 0}
        aria-label={job.kind === 'training' ? '目前訓練階段進度' : '檢測進度'}
      />
      {job.gpu && (
        <p className="text-xs text-muted-foreground">
          訓練 GPU {job.gpu.index} · {job.gpu.name}
        </p>
      )}
    </div>
  );
}
