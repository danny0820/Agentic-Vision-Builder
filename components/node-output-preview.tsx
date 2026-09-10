'use client';
import { useState } from 'react';
import { Minus, Plus } from 'lucide-react';
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '@/components/ui/collapsible';
import { labels, type NodeOutput } from '@/lib/inspection';
export default function NodeOutputPreview({
  output,
  stale,
  running,
}: {
  output?: NodeOutput;
  stale: boolean;
  running: boolean;
}) {
  const [zoom, setZoom] = useState(1);
  return (
    <div className="node-output">
      {output ? (
        <>
          <p className={stale ? 'stale-output' : ''}>
            {stale
              ? '設定或試跑圖片已變更 · 此為舊輸出'
              : `${output.shape[1]} × ${output.shape[0]} · ${output.ms} ms`}
          </p>
          <div className="zoom-controls">
            <button
              aria-label="縮小節點輸出"
              onClick={() => setZoom((z) => Math.max(0.5, z - 0.25))}
            >
              <Minus size={13} />
            </button>
            <span>{Math.round(zoom * 100)}%</span>
            <button
              aria-label="放大節點輸出"
              onClick={() => setZoom((z) => Math.min(4, z + 0.25))}
            >
              <Plus size={13} />
            </button>
            <button onClick={() => setZoom(1)}>適合寬度</button>
          </div>
          <div className="node-output-scroll">
            {/* Local job images are generated dynamically. */}
            {/* eslint-disable-next-line next/no-img-element */}
            <img
              src={output.url}
              alt={`${labels[output.kind]}實際輸出`}
              draggable={false}
              style={{ width: `${zoom * 100}%`, maxWidth: 'none' }}
            />
          </div>
          {output.kind === 'dinov3' && (
            <>
              <strong>Anomaly map · 異常程度熱圖</strong>
              <div className="anomaly-scale">
                <span>0 低異常</span>
                <span>1 高異常</span>
              </div>
              <p>
                固定 0–1 色階，不逐張拉伸對比。這是異常分數圖，threshold
                節點才產生 OK／NG 判定。
              </p>
            </>
          )}
          <Collapsible>
            <CollapsibleTrigger className="payload-toggle">
              顯示／收合數值資料
            </CollapsibleTrigger>
            <CollapsibleContent>
              <pre>{JSON.stringify(output.payload, null, 2)}</pre>
            </CollapsibleContent>
          </Collapsible>
        </>
      ) : (
        <p>
          {running
            ? '執行中，等待此節點完成…'
            : '尚無輸出。先選擇圖片，再按節點上的「執行」。'}
        </p>
      )}
    </div>
  );
}
