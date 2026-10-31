'use client';

// Spotlight on the real UI element the Agent is acting on ('act'), showing
// you ('show') or waiting for you to press ('handoff'). The ring follows the
// element through scroll, resize and re-renders; it never takes clicks.

import { useEffect, useId, useRef, useState, type RefObject } from 'react';
import {
  ArrowDown,
  ArrowLeftRight,
  ArrowUp,
  Check,
  Hand,
  LoaderCircle,
  LocateFixed,
  SkipForward,
} from 'lucide-react';
import { HANDOFF_TARGETS, notifyAgentHandoff } from '@/lib/agent-bridge';
import { useAgentUi, type AgentSpotlight } from '@/lib/agent-ui-store';
import {
  agentAnchorFrame,
  agentTopInset,
  agentVisibility,
  revealAgentElement,
  useAgentTopInset,
  visibleAgentAnchor,
  type AgentAnchorFrame,
  type AgentBox,
} from '@/hooks/use-agent-run';

// 'above'/'below'/'aside': scrolled out of view (the page or a list);
// 'missing': not rendered, or cut off where scrolling cannot help.
type Track = 'pending' | 'found' | 'missing' | 'above' | 'below' | 'aside';

const EDGE_COPY = {
  above: '目標在上方，帶我過去',
  below: '目標在下方，帶我過去',
  aside: '目標在列表旁邊，帶我過去',
} as const;
// 'free' floats in an open spot without an arrow; 'center' is used when the
// target cannot be found at all.
type Placement = 'below' | 'above' | 'left' | 'right' | 'free' | 'center';

const RING_PAD = { act: 6, show: 8, handoff: 8 } as const;
// Anchors often appear a moment after navigation; do not flash "missing".
const MISSING_GRACE_MS = 260;
const RESOLVE_EVERY_MS = 400;
const LEAVE_MS = 220;

const clamp = (value: number, min: number, max: number) =>
  Math.min(Math.max(value, min), Math.max(min, max));

type Box = AgentBox;

const overlaps = (a: Box | null, b: Box) =>
  !!a &&
  a.left < b.right &&
  a.right > b.left &&
  a.top < b.bottom &&
  a.bottom > b.top;

function ringRadius(element: HTMLElement, pad: number) {
  const radius =
    Number.parseFloat(getComputedStyle(element).borderTopLeftRadius) || 0;
  return Math.min(radius + pad, 28);
}

export function AgentOpSpotlight() {
  const spotlight = useAgentUi((state) => state.spotlight);
  const [shown, setShown] = useState<AgentSpotlight | null>(spotlight);
  const [leaving, setLeaving] = useState(false);
  // Keep the last spotlight for a short fade-out after it is cleared.
  if (spotlight && spotlight !== shown) {
    setShown(spotlight);
    setLeaving(false);
  } else if (!spotlight && shown && !leaving) setLeaving(true);
  useEffect(() => {
    if (!leaving) return;
    const timer = setTimeout(() => {
      setShown(null);
      setLeaving(false);
    }, LEAVE_MS);
    return () => clearTimeout(timer);
  }, [leaving]);
  // The operating bar already announces steps and handoffs; only highlights
  // that explain something ('show') need their own announcement.
  const announcement =
    spotlight?.mode === 'show' ? (spotlight.label ?? '') : '';
  return (
    <>
      <span className="sr-only" aria-live="polite">
        {announcement}
      </span>
      {shown && (
        <SpotlightFrame
          key={`${shown.mode}|${shown.anchor}|${shown.stepId ?? ''}`}
          spotlight={shown}
          leaving={leaving}
        />
      )}
    </>
  );
}

function SpotlightFrame({
  spotlight,
  leaving,
}: {
  spotlight: AgentSpotlight;
  leaving: boolean;
}) {
  const ringRef = useRef<HTMLDivElement>(null);
  const tagRef = useRef<HTMLDivElement>(null);
  const calloutRef = useRef<HTMLElement>(null);
  const elementRef = useRef<HTMLElement | null>(null);
  const [track, setTrack] = useState<Track>('pending');
  const [placement, setPlacement] = useState<Placement>('below');
  const top = useAgentTopInset();
  const follow = useAgentUi((state) => state.follow);
  const { anchor, mode } = spotlight;

  // One frame loop measures the target and writes positions straight to the
  // DOM, so following a scrolling element never re-renders React.
  useEffect(() => {
    const pad = RING_PAD[mode];
    let frame = 0;
    let element: HTMLElement | null = null;
    let geometry: AgentAnchorFrame | null = null;
    let resolvedAt = Number.NEGATIVE_INFINITY;
    let inset = agentTopInset();
    // The operating bar is avoided by the tag and the callout.
    let bar: Box | null = null;
    let radius = 12;
    let missingSince: number | null = null;
    let lastTrack: Track = 'pending';
    let lastPlacement: Placement | null = null;

    // `rect` is the part of the target you can see (cut by scrolling lists,
    // canvases and the top bar), so the ring never spills onto other panels.
    const layout = (rect: Box, state: Track) => {
      const width = window.innerWidth;
      const height = window.innerHeight;
      const rectWidth = rect.right - rect.left;
      const rectHeight = rect.bottom - rect.top;
      const ring = ringRef.current;
      const tag = tagRef.current;
      const callout = calloutRef.current;
      // Read every size first, then write, so the loop never forces layout.
      const tagWidth = tag?.offsetWidth ?? 0;
      const tagHeight = tag?.offsetHeight ?? 0;
      const boxWidth = callout?.offsetWidth ?? 0;
      const boxHeight = callout?.offsetHeight ?? 0;
      if (ring) {
        ring.style.transform = `translate3d(${rect.left - pad}px, ${rect.top - pad}px, 0)`;
        ring.style.width = `${rectWidth + pad * 2}px`;
        ring.style.height = `${rectHeight + pad * 2}px`;
        ring.style.borderRadius = `${radius}px`;
        // A target scrolled out of view gets the edge pill, not a ring.
        ring.dataset.ready = state === 'found' ? 'true' : 'false';
      }
      if (tag) {
        const x = clamp(rect.left - pad, 8, width - tagWidth - 8);
        let y = rect.top - pad - tagHeight - 8;
        if (
          y < inset + 4 ||
          overlaps(bar, {
            left: x,
            right: x + tagWidth,
            top: y,
            bottom: y + tagHeight,
          })
        )
          y = rect.bottom + pad + 8;
        tag.style.transform = `translate3d(${x}px, ${y}px, 0)`;
        tag.dataset.ready = 'true';
      }
      if (!callout) return;
      // Try attached placements first, then free spots; the callout must
      // never cover the button it asks you to press, and should not cover
      // the operating bar either.
      const gap = 14;
      const target: Box = {
        left: rect.left - pad,
        top: rect.top - pad,
        right: rect.right + pad,
        bottom: rect.bottom + pad,
      };
      const centerX = clamp(
        rect.left + rectWidth / 2 - boxWidth / 2,
        12,
        width - boxWidth - 12,
      );
      const centerY = clamp(
        rect.top + rectHeight / 2 - boxHeight / 2,
        inset + 8,
        height - boxHeight - 12,
      );
      const floor = bar && bar.top > height / 2 ? bar.top - 12 : height - 20;
      const docks: [Placement, number, number][] = [
        ['free', (width - boxWidth) / 2, floor - boxHeight],
        ['free', (width - boxWidth) / 2, inset + 8],
      ];
      const candidates: [Placement, number, number][] =
        state === 'found'
          ? [
              ['below', centerX, target.bottom + gap],
              ['above', centerX, target.top - gap - boxHeight],
              ['right', target.right + gap, centerY],
              ['left', target.left - gap - boxWidth, centerY],
              ...docks,
            ]
          : docks;
      const boxAt = (x: number, y: number): Box => ({
        left: x,
        top: y,
        right: x + boxWidth,
        bottom: y + boxHeight,
      });
      const usable = (box: Box) =>
        box.left >= 8 &&
        box.right <= width - 8 &&
        box.top >= inset + 4 &&
        box.bottom <= height - 8 &&
        !overlaps(target, box);
      const [next, x, y] =
        candidates.find(
          ([, left, top]) =>
            usable(boxAt(left, top)) && !overlaps(bar, boxAt(left, top)),
        ) ??
        candidates.find(([, left, top]) => usable(boxAt(left, top))) ??
        docks[0];
      callout.style.transform = `translate3d(${Math.round(x)}px, ${Math.round(y)}px, 0)`;
      if (next === 'below' || next === 'above')
        callout.style.setProperty(
          '--agent-op-arrow',
          `${clamp(rect.left + rectWidth / 2 - x, 18, boxWidth - 18)}px`,
        );
      else if (next === 'left' || next === 'right')
        callout.style.setProperty(
          '--agent-op-arrow-y',
          `${clamp(rect.top + rectHeight / 2 - y, 18, boxHeight - 18)}px`,
        );
      callout.dataset.ready = 'true';
      if (next !== lastPlacement) {
        lastPlacement = next;
        setPlacement(next);
      }
    };

    const tick = (now: number) => {
      if (
        !element ||
        !element.isConnected ||
        now - resolvedAt > RESOLVE_EVERY_MS
      ) {
        const next = visibleAgentAnchor(anchor);
        if (next && next !== element) radius = ringRadius(next, pad);
        element = next;
        geometry = next ? agentAnchorFrame(next) : null;
        elementRef.current = next;
        resolvedAt = now;
        inset = agentTopInset();
        bar =
          document.querySelector('.agent-op-bar')?.getBoundingClientRect() ??
          null;
      }
      const seen =
        element && geometry ? agentVisibility(element, geometry, inset) : null;
      let state: Track;
      // A target cut off where scrolling cannot help (a canvas node panned
      // out of its pane) counts as missing, like one that is not rendered.
      if (
        !seen ||
        seen.rect.width <= 0 ||
        seen.rect.height <= 0 ||
        seen.hidden === 'clipped'
      ) {
        missingSince ??= now;
        state = now - missingSince >= MISSING_GRACE_MS ? 'missing' : lastTrack;
        // The centered callout must not keep the last target's offset.
        if (state === 'missing' && calloutRef.current)
          calloutRef.current.style.transform = '';
      } else {
        missingSince = null;
        // Pinned chrome such as the top bar's tabs counts as on screen;
        // only scrolled content is ever above or below.
        state = seen.box
          ? 'found'
          : seen.hidden === 'above' || seen.hidden === 'aside'
            ? seen.hidden
            : 'below';
        layout(seen.box ?? seen.rect, state);
      }
      if (state !== lastTrack) {
        lastTrack = state;
        setTrack(state);
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [anchor, mode]);

  function revealTarget() {
    if (elementRef.current) revealAgentElement(elementRef.current);
  }

  const missing = track === 'missing';
  const offscreen = track === 'above' || track === 'below' || track === 'aside';
  const fading = leaving ? 'true' : undefined;
  return (
    <>
      {!missing && (
        <div
          ref={ringRef}
          className="agent-op-ring"
          data-mode={mode}
          data-leaving={fading}
          aria-hidden="true"
        />
      )}
      {!missing && !offscreen && mode === 'show' && spotlight.label && (
        <div
          ref={tagRef}
          className="agent-op-tag"
          data-leaving={fading}
          aria-hidden="true"
        >
          <LocateFixed size={13} aria-hidden="true" />
          <span>{spotlight.label}</span>
        </div>
      )}
      {offscreen && mode !== 'act' && !leaving && (
        <button
          type="button"
          className="agent-op-edge"
          data-edge={track}
          data-mode={mode}
          style={track === 'above' ? { top: top + 64 } : undefined}
          onClick={revealTarget}
        >
          {track === 'above' ? (
            <ArrowUp size={14} aria-hidden="true" />
          ) : track === 'aside' ? (
            <ArrowLeftRight size={14} aria-hidden="true" />
          ) : (
            <ArrowDown size={14} aria-hidden="true" />
          )}
          {EDGE_COPY[track]}
        </button>
      )}
      {mode === 'handoff' && (
        <HandoffCallout
          calloutRef={calloutRef}
          spotlight={spotlight}
          placement={missing ? 'center' : placement}
          missing={missing}
          leaving={leaving}
        />
      )}
      {missing && mode !== 'handoff' && (
        <div
          className="agent-op-missing"
          data-mode={mode}
          data-leaving={fading}
          style={{ top: top + 68 }}
          aria-hidden="true"
        >
          <span className="agent-op-missing-icon">
            <LocateFixed size={15} />
          </span>
          <span className="agent-op-missing-copy">
            <small>
              {mode === 'show'
                ? '目前畫面看不到這個位置'
                : follow
                  ? 'J.A.R.V.I.S. 正在操作，畫面上找不到對應位置'
                  : 'J.A.R.V.I.S. 正在背景操作（未跟隨畫面）'}
            </small>
            <span>{spotlight.label || '畫面上找不到對應的元素'}</span>
          </span>
        </div>
      )}
    </>
  );
}

function HandoffCallout({
  calloutRef,
  spotlight,
  placement,
  missing,
  leaving,
}: {
  calloutRef: RefObject<HTMLElement | null>;
  spotlight: AgentSpotlight;
  placement: Placement;
  missing: boolean;
  leaving: boolean;
}) {
  const controls = useAgentUi((state) => state.controls);
  const pending = useAgentUi((state) => state.activeRun?.pending ?? null);
  const [skipping, setSkipping] = useState(false);
  const [failure, setFailure] = useState('');
  const titleId = useId();
  const target =
    pending?.kind === 'handoff' && pending.step_id === spotlight.stepId
      ? pending.target
      : null;
  const action = target ? HANDOFF_TARGETS[target]?.label : undefined;
  const stepId = spotlight.stepId;
  const blocked = !!spotlight.blocked;
  // Settings edited right in the panel have no save button: you say when
  // they are set (applying 開啟節點操作 says so too).
  const confirm = target === 'pipeline.configure' && !blocked;

  async function skip() {
    if (!controls || !stepId || skipping) return;
    setSkipping(true);
    setFailure('');
    try {
      await controls.skipHandoff(stepId);
    } catch (error) {
      setFailure(
        error instanceof Error && error.message
          ? error.message
          : '沒有略過成功，請再試一次',
      );
    } finally {
      setSkipping(false);
    }
  }

  return (
    <section
      ref={calloutRef}
      className="agent-op-callout"
      data-placement={placement}
      data-leaving={leaving ? 'true' : undefined}
      data-blocked={blocked ? 'true' : undefined}
      aria-labelledby={titleId}
    >
      <span className="agent-op-callout-arrow" aria-hidden="true" />
      <div className="agent-op-callout-head">
        <span className="agent-op-callout-icon" aria-hidden="true">
          <Hand size={14} />
        </span>
        <strong id={titleId}>{blocked ? '先切回原專案' : '換你操作'}</strong>
        {action && <span className="agent-op-callout-action">{action}</span>}
      </div>
      <p>
        {spotlight.label ||
          (action ? `請按「${action}」` : '請完成畫面上標示的操作')}
      </p>
      <div className="agent-op-callout-foot">
        <small role={failure ? 'alert' : undefined}>
          {failure ||
            (blocked
              ? '切回後會再標示要按的按鈕'
              : confirm
                ? '設定好後按「完成」，J.A.R.V.I.S. 會接著做'
                : missing
                  ? `畫面上暫時找不到${action ? `「${action}」` : '這個按鈕'}，請手動完成，J.A.R.V.I.S. 會自動接著做`
                  : '你按下後，J.A.R.V.I.S. 會自動接著做')}
        </small>
        {confirm && target && (
          <button
            type="button"
            className="agent-op-skip"
            onClick={() => notifyAgentHandoff(target)}
            disabled={leaving}
          >
            <Check size={13} aria-hidden="true" />
            完成
          </button>
        )}
        {spotlight.canSkip && stepId && (
          <button
            type="button"
            className="agent-op-skip"
            onClick={() => void skip()}
            disabled={skipping || leaving || !controls}
            aria-busy={skipping || undefined}
          >
            {skipping ? (
              <LoaderCircle
                className="agent-op-spin"
                size={13}
                aria-hidden="true"
              />
            ) : (
              <SkipForward size={13} aria-hidden="true" />
            )}
            略過
          </button>
        )}
      </div>
    </section>
  );
}
