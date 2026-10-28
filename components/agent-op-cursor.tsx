'use client';

// Ghost cursor: shows where the Agent is about to act. It glides between
// targets (CSS transition on `translate`), rides along with the spotlighted
// element while the page scrolls, and pulses when the Agent "clicks".

import { useEffect, useRef } from 'react';
import { useAgentUi } from '@/lib/agent-ui-store';
import {
  agentAnchorFrame,
  agentHotspot,
  agentTopInset,
  agentVisibility,
  visibleAgentAnchor,
  type AgentAnchorFrame,
} from '@/hooks/use-agent-run';

const THINKING = {
  planning: '規劃步驟',
  deciding: '思考下一步',
  summarizing: '整理結果',
} as const;

export function AgentOpCursor() {
  const cursor = useAgentUi((state) => state.cursor);
  // The cursor sits on the spotlighted element; handoffs are yours to press.
  const anchor = useAgentUi((state) =>
    state.spotlight && state.spotlight.mode !== 'handoff'
      ? state.spotlight.anchor
      : null,
  );
  // A 'show' highlight carries its message on the ring's own tag.
  const showing = useAgentUi((state) => state.spotlight?.mode === 'show');
  const phase = useAgentUi((state) =>
    state.activeRun?.status === 'running'
      ? (state.activeRun.thinking?.phase ?? null)
      : null,
  );
  const ref = useRef<HTMLDivElement>(null);
  const placed = useRef(false);

  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    if (!cursor.visible) {
      placed.current = false;
      return;
    }
    const place = (x: number, y: number) => {
      node.style.translate = `${Math.round(x)}px ${Math.round(y)}px`;
      // Keep the label on screen near the right edge.
      node.dataset.flip = x > window.innerWidth - 260 ? 'true' : 'false';
    };
    if (!placed.current) {
      // Appear where the Agent starts, then glide to every next target.
      node.dataset.instant = 'true';
      place(cursor.x, cursor.y);
      void node.offsetWidth;
      node.dataset.instant = 'false';
      placed.current = true;
    }
    let frame = 0;
    let element: HTMLElement | null = null;
    let geometry: AgentAnchorFrame | null = null;
    let inset = agentTopInset();
    let resolvedAt = Number.NEGATIVE_INFINITY;
    const tick = (now: number) => {
      if (
        anchor &&
        (!element || !element.isConnected || now - resolvedAt > 400)
      ) {
        element = visibleAgentAnchor(anchor);
        geometry = element ? agentAnchorFrame(element) : null;
        inset = agentTopInset();
        resolvedAt = now;
      }
      // Ride along with the part of the target you can see; a target
      // scrolled or clipped away keeps the cursor where it was sent.
      const box =
        element && geometry
          ? agentVisibility(element, geometry, inset).box
          : null;
      if (box) {
        const point = agentHotspot(box);
        place(point.x, point.y);
      } else place(cursor.x, cursor.y);
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [cursor.visible, cursor.x, cursor.y, anchor]);

  const thinking = !cursor.label && phase ? THINKING[phase] : '';
  const label = showing ? '' : cursor.label || thinking;
  return (
    <div
      ref={ref}
      className="agent-op-cursor"
      data-visible={cursor.visible ? 'true' : 'false'}
      aria-hidden="true"
    >
      <svg
        className="agent-op-pointer"
        width="20"
        height="22"
        viewBox="0 0 20 22"
        focusable="false"
      >
        <path d="M2 1.5v16.3l4.4-4 2.9 6.4 3.1-1.4-2.9-6.3h6z" />
      </svg>
      {cursor.clicking && <span className="agent-op-ripple" />}
      {cursor.visible && label && (
        <span
          key={label}
          className="agent-op-cursor-label"
          data-thinking={thinking ? 'true' : undefined}
        >
          <span className="agent-op-cursor-text">{label}</span>
          {thinking && (
            <span className="agent-op-dots">
              <i />
              <i />
              <i />
            </span>
          )}
        </span>
      )}
    </div>
  );
}
