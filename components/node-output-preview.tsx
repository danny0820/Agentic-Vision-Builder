'use client';
import { useState } from 'react';
import { resultLabel } from '@/lib/result-presentation';
import { ChevronLeft, ChevronRight, X } from 'lucide-react';
import {
  decisionLabel,
  labels,
  type Kind,
  type Method,
  type NodeOutput,
} from '@/lib/inspection';

type PreviewImage = Pick<NodeOutput, 'image_id' | 'url' | 'kind'> &
  Partial<Pick<NodeOutput, 'payload'>>;

export default function NodeOutputPreview({
  kind,
  method,
  entries,
  running,
  onClose,
  initialImageId,
}: {
  kind: Kind;
  method: Method;
  entries: {
    output: PreviewImage;
    name: string;
    stale: boolean;
    previousRun?: boolean;
  }[];
  running: boolean;
  onClose: () => void;
  initialImageId?: string;
}) {
  // Input starts at the trial image; processed nodes start at the latest output.
  const [selectedImageId, setSelectedImageId] = useState<string | null>(
    initialImageId || null,
  );
  const selectedIndex = entries.findIndex(
    (e) => e.output.image_id === selectedImageId,
  );
  const index =
    selectedIndex < 0
      ? kind === 'input' && entries.length
        ? 0
        : entries.length - 1
      : selectedIndex;
  const entry = entries[index];
  return (
    <section
      className="node-output-preview nodrag nopan nowheel"
      aria-label={`${labels[kind]}輸出圖片`}
    >
      <div className="node-output-header">
        <strong>{labels[kind]}</strong>
        <button type="button" aria-label="收合輸出圖片" onClick={onClose}>
          <X size={14} />
        </button>
      </div>
      <div className="node-output-frame">
        {entry ? (
          <OutputImage
            key={entry.output.url}
            output={entry.output}
            method={method}
          />
        ) : (
          <output className="node-output-empty">
            {['input', 'train_input'].includes(kind)
              ? kind === 'train_input'
                ? '尚未選取訓練圖片；請在流程的訓練圖片清單選圖。'
                : '尚無待測圖片'
              : running
                ? '等待此節點輸出圖片…'
                : '此節點尚無待測圖輸出'}
          </output>
        )}
      </div>
      {entry && (
        <div className="node-output-caption">
          <span title={entry.name}>{entry.name}</span>
          {entry.stale && (
            <span className="stale-output">設定已變更 · 舊輸出</span>
          )}
          {!entry.stale && entry.previousRun && (
            <span className="stale-output">較早工作輸出</span>
          )}
        </div>
      )}
      {entry?.output.payload && (
        <div className="node-output-values">
          {typeof entry.output.payload.image_score === 'number' && (
            <span>整圖分數 {entry.output.payload.image_score.toFixed(4)}</span>
          )}
          {entry.output.payload.decision ||
          entry.output.payload.classes ||
          entry.output.payload.detections ? (
            <span>{resultLabel(method, entry.output.payload)}</span>
          ) : null}
          {method === 'patchcore' &&
            entry.output.payload.decision === 'NG' &&
            Array.isArray(entry.output.payload.regions) &&
            entry.output.payload.regions.length === 0 && (
              <span>整圖 NG，目前顯示條件下無定位框</span>
            )}
        </div>
      )}
      <div className="node-output-navigation">
        <button
          type="button"
          aria-label="上一張輸出圖片"
          disabled={index <= 0}
          onClick={() => setSelectedImageId(entries[index - 1].output.image_id)}
        >
          <ChevronLeft size={14} />
          上一張
        </button>
        <output aria-live="polite">
          {entry ? index + 1 : 0} / {entries.length}
        </output>
        <button
          type="button"
          aria-label="下一張輸出圖片"
          disabled={index >= entries.length - 1}
          onClick={() => setSelectedImageId(entries[index + 1].output.image_id)}
        >
          下一張
          <ChevronRight size={14} />
        </button>
      </div>
    </section>
  );
}

function OutputImage({
  output,
  method,
}: {
  output: PreviewImage;
  method: Method;
}) {
  const [failed, setFailed] = useState(false);
  const decision = output.payload?.decision;
  const status =
    method === 'classifier' &&
    ['result', 'classifier', 'classification_decision'].includes(output.kind)
      ? {
          label: resultLabel(method, output.payload || {}),
          tone: 'recognition',
        }
      : method === 'patchcore' && output.kind === 'result' && decision === 'OK'
        ? { label: decisionLabel(decision), tone: 'OK' }
        : method === 'patchcore' &&
            output.kind === 'result' &&
            decision === 'NG'
          ? { label: decisionLabel(decision), tone: 'NG' }
          : null;
  return !output.url ? (
    <output className="node-output-empty">此節點輸出為資料，沒有圖片</output>
  ) : failed ? (
    <output className="node-output-empty">無法載入這張輸出圖片</output>
  ) : (
    <>
      {/* Input displays dataset originals; other nodes display generated outputs. */}
      {/* eslint-disable-next-line next/no-img-element */}
      <img
        src={output.url}
        alt={`${labels[output.kind]}實際輸出`}
        draggable={false}
        onError={() => setFailed(true)}
      />
      {status && (
        <output
          className={`result-image-status ${status.tone}`}
          aria-label={`檢測結果：${status.label}`}
        >
          {status.label}
        </output>
      )}
    </>
  );
}
