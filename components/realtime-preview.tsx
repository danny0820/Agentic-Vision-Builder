'use client';

import { useEffect, useRef, useState } from 'react';
import { ArrowUpRight, Video } from 'lucide-react';
import type { RealtimeSession } from '@/lib/custom-flow';
import { realtimeActivity } from '@/lib/agent-activity';
import AgentActivity from '@/components/agent-activity';
import StudioButton from '@/components/studio-button';
import './realtime-preview.css';

export type RealtimePreviewFrame = {
  projectId: string;
  sessionId: string;
  frameId: number;
  blob: Blob;
  receivedAt: number;
};

export default function RealtimePreview({
  projectId,
  session,
  preview,
  onOpenRealtime,
}: {
  projectId?: string | null;
  session?: RealtimeSession | null;
  preview?: RealtimePreviewFrame | null;
  onOpenRealtime: () => void;
}) {
  const currentSession =
    projectId && session?.project_id === projectId ? session : null;
  const frame =
    preview?.projectId === projectId &&
    preview?.sessionId === currentSession?.id
      ? preview
      : null;
  const imageRef = useRef<HTMLImageElement>(null);
  const [expiredFrame, setExpiredFrame] = useState<RealtimePreviewFrame | null>(
    null,
  );

  useEffect(() => {
    const image = imageRef.current;
    if (!frame || !image) return;
    // Each view owns its URL; the full workbench can revoke its own safely.
    const url = URL.createObjectURL(frame.blob);
    image.src = url;
    return () => {
      image.removeAttribute('src');
      URL.revokeObjectURL(url);
    };
  }, [frame]);

  useEffect(() => {
    if (!frame) return;
    const timer = setTimeout(
      () => setExpiredFrame(frame),
      Math.max(0, frame.receivedAt + 3001 - Date.now()),
    );
    return () => clearTimeout(timer);
  }, [frame]);

  const retained =
    currentSession?.status !== 'running' || expiredFrame === frame;
  const activity = currentSession ? realtimeActivity(currentSession) : null;

  return (
    <section className="realtime-preview" aria-label="影片與即時檢測預覽">
      <header className="realtime-preview-header">
        <div>
          <h3>檢測畫面預覽</h3>
          {activity && (
            <AgentActivity
              activity={{
                ...activity,
                detail: currentSession?.error || undefined,
              }}
            />
          )}
        </div>
        <StudioButton
          type="button"
          className="secondary"
          onClick={onOpenRealtime}
        >
          前往影片與即時檢測 <ArrowUpRight size={15} />
        </StudioButton>
      </header>
      {currentSession && (
        <p className="realtime-preview-count">
          已處理 {currentSession.processed_frames} 張影格
        </p>
      )}
      {frame ? (
        <figure>
          {/* eslint-disable-next-line next/no-img-element -- The shared JPEG Blob belongs to this exact completed inference frame. */}
          <img
            key={`${frame.sessionId}-${frame.frameId}`}
            ref={imageRef}
            alt={`已完成檢測的影格 ${frame.frameId}`}
          />
          <figcaption>
            已接收影格 #{frame.frameId}
            {retained && ' · 保留畫面（非即時更新）'}
          </figcaption>
        </figure>
      ) : (
        <div className="realtime-preview-empty">
          <Video size={30} aria-hidden />
          <p>
            {activity?.tone === 'working'
              ? '正在等待第一張已完成的檢測畫面。'
              : '尚無檢測畫面。前往影片與即時檢測頁面開始測試。'}
          </p>
        </div>
      )}
    </section>
  );
}
