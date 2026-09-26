'use client';

import {
  useEffect,
  useRef,
  useState,
  type PointerEvent,
  type ReactNode,
} from 'react';
import { Bot, Maximize2, Minus, Grip, LoaderCircle } from 'lucide-react';
import { useAgentConversation } from '@/components/agent-conversation-provider';
import './agent-floating-window.css';

type Bounds = { x: number; y: number; width: number; height: number };
export function clampAgentBounds(
  bounds: Bounds,
  width: number,
  height: number,
): Bounds {
  const availableWidth = Math.max(0, width - 32);
  const availableHeight = Math.max(0, height - 32);
  const nextWidth = Math.min(
    availableWidth,
    Math.max(Math.min(320, availableWidth), bounds.width),
  );
  const nextHeight = Math.min(
    availableHeight,
    Math.max(Math.min(360, availableHeight), bounds.height),
  );
  return {
    width: nextWidth,
    height: nextHeight,
    x: Math.max(16, Math.min(bounds.x, width - nextWidth - 16)),
    y: Math.max(16, Math.min(bounds.y, height - nextHeight - 16)),
  };
}
function resizeFromTopLeft(bounds: Bounds, dx: number, dy: number): Bounds {
  const right = bounds.x + bounds.width;
  const bottom = bounds.y + bounds.height;
  const width = Math.min(
    right - 16,
    Math.max(Math.min(320, right - 16), bounds.width - dx),
  );
  const height = Math.min(
    bottom - 16,
    Math.max(Math.min(360, bottom - 16), bounds.height - dy),
  );
  return { x: right - width, y: bottom - height, width, height };
}
export default function AgentFloatingWindow({
  open,
  onMinimize,
  onExpand,
  children,
}: {
  open: boolean;
  onMinimize: () => void;
  onExpand: () => void;
  children: ReactNode;
}) {
  const [bounds, setBounds] = useState<Bounds>({
    x: 16,
    y: 16,
    width: 400,
    height: 520,
  });
  const [narrow, setNarrow] = useState(false);
  const gesture = useRef<{
    mode: 'move' | 'resize';
    x: number;
    y: number;
    bounds: Bounds;
  } | null>(null);
  useEffect(() => {
    function resize() {
      setNarrow(window.innerWidth < 640);
      setBounds((current) =>
        clampAgentBounds(current, window.innerWidth, window.innerHeight),
      );
    }
    const frame = requestAnimationFrame(() => {
      setBounds(
        clampAgentBounds(
          {
            x: window.innerWidth - 416,
            y: window.innerHeight - 536,
            width: 400,
            height: 520,
          },
          window.innerWidth,
          window.innerHeight,
        ),
      );
      resize();
    });
    window.addEventListener('resize', resize);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener('resize', resize);
    };
  }, []);
  function start(event: PointerEvent<HTMLElement>, mode: 'move' | 'resize') {
    if (narrow || event.button !== 0) return;
    if (
      mode === 'move' &&
      (event.target as HTMLElement).closest('button,select')
    )
      return;
    gesture.current = { mode, x: event.clientX, y: event.clientY, bounds };
    event.currentTarget.setPointerCapture(event.pointerId);
    event.preventDefault();
  }
  function move(event: PointerEvent<HTMLElement>) {
    const current = gesture.current;
    if (!current) return;
    const dx = event.clientX - current.x,
      dy = event.clientY - current.y;
    if (current.mode === 'resize') {
      setBounds(resizeFromTopLeft(current.bounds, dx, dy));
      return;
    }
    setBounds(
      clampAgentBounds(
        {
          ...current.bounds,
          x: current.bounds.x + dx,
          y: current.bounds.y + dy,
        },
        window.innerWidth,
        window.innerHeight,
      ),
    );
  }
  function size(width: number, height: number) {
    setBounds((current) =>
      clampAgentBounds(
        { ...current, width, height },
        window.innerWidth,
        window.innerHeight,
      ),
    );
  }
  if (!open) return null;
  return (
    <aside
      className={`agent-floating-window${narrow ? ' is-narrow' : ''}`}
      aria-label="Agent 小視窗"
      style={
        narrow
          ? { height: bounds.height }
          : {
              left: bounds.x,
              top: bounds.y,
              width: bounds.width,
              height: bounds.height,
            }
      }
    >
      <header
        className="agent-floating-titlebar"
        onPointerDown={(event) => start(event, 'move')}
        onPointerMove={move}
        onPointerUp={() => {
          gesture.current = null;
        }}
        onPointerCancel={() => {
          gesture.current = null;
        }}
      >
        <Bot size={16} />
        <strong>AI 檢測助理</strong>
        <select
          aria-label="Agent 視窗大小"
          defaultValue="default"
          onChange={(event) => {
            const value = event.target.value;
            size(
              value === 'small' ? 320 : value === 'large' ? 560 : 400,
              value === 'small' ? 360 : value === 'large' ? 680 : 520,
            );
          }}
        >
          <option value="small">小</option>
          <option value="default">標準</option>
          <option value="large">大</option>
        </select>
        <button
          type="button"
          aria-label="放大至 Agent 工作台"
          title="放大至 Agent 工作台"
          onClick={onExpand}
        >
          <Maximize2 size={15} />
        </button>
        <button
          type="button"
          aria-label="收合 Agent"
          title="收合 Agent"
          onClick={onMinimize}
        >
          <Minus size={16} />
        </button>
      </header>
      <div className="agent-floating-content">{children}</div>
      {!narrow && (
        <button
          type="button"
          className="agent-floating-resize"
          aria-label="從左上角調整 Agent 視窗大小，使用方向鍵"
          title="拖曳左上角調整大小"
          onPointerDown={(event) => start(event, 'resize')}
          onPointerMove={move}
          onPointerUp={() => {
            gesture.current = null;
          }}
          onPointerCancel={() => {
            gesture.current = null;
          }}
          onKeyDown={(event) => {
            const delta = event.shiftKey ? 40 : 10;
            if (
              !['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(
                event.key,
              )
            )
              return;
            event.preventDefault();
            setBounds((current) =>
              resizeFromTopLeft(
                current,
                event.key === 'ArrowLeft'
                  ? -delta
                  : event.key === 'ArrowRight'
                    ? delta
                    : 0,
                event.key === 'ArrowUp'
                  ? -delta
                  : event.key === 'ArrowDown'
                    ? delta
                    : 0,
              ),
            );
          }}
        >
          <Grip size={13} />
        </button>
      )}
    </aside>
  );
}
export function AgentLauncher({ onOpen }: { onOpen: () => void }) {
  const { pending, tasks, messages } = useAgentConversation();
  const working =
    pending === 'generate' ||
    tasks.tasks.some(
      (task) => task.status === 'running' || task.status === 'pending',
    );
  const updated =
    messages.at(-1)?.role === 'assistant' ||
    tasks.tasks.some((task) =>
      ['completed', 'failed', 'interrupted'].includes(task.status),
    );
  return (
    <button
      type="button"
      className="agent-launcher"
      onClick={onOpen}
      aria-label={working ? '開啟 Agent，工作進行中' : '開啟 Agent'}
    >
      {working ? (
        <LoaderCircle size={19} className="agent-activity-spinner" />
      ) : (
        <Bot size={19} />
      )}
      <span>Agent</span>
      {updated && !working && <i aria-label="有新狀態" />}
    </button>
  );
}

export function AgentSurface({
  full,
  open,
  onOpen,
  onMinimize,
  onExpand,
  onReturn,
  children,
}: {
  full: boolean;
  open: boolean;
  onOpen: () => void;
  onMinimize: () => void;
  onExpand: () => void;
  onReturn?: () => void;
  children: ReactNode;
}) {
  if (full)
    return (
      <div className="agent-workspace">
        {onReturn && (
          <button
            type="button"
            className="secondary agent-return-workspace"
            onClick={onReturn}
          >
            返回剛才工作頁
          </button>
        )}
        {children}
      </div>
    );
  return (
    <>
      {!open && <AgentLauncher onOpen={onOpen} />}
      <AgentFloatingWindow
        open={open}
        onMinimize={onMinimize}
        onExpand={onExpand}
      >
        {children}
      </AgentFloatingWindow>
    </>
  );
}
