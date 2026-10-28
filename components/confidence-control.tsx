'use client';
import { useId } from 'react';

export default function ConfidenceControl({
  value,
  disabled,
  onChange,
  anchor = 'calibration.confidence',
  agentBadge,
}: {
  value: number;
  disabled: boolean;
  onChange: (value: number) => void;
  // Spotlight anchor for the Agent bridge.
  anchor?: string;
  // `from → to` badge while the Agent's latest change is highlighted.
  agentBadge?: string;
}) {
  const id = useId();
  return (
    <div
      className="calibration-threshold"
      data-agent-anchor={anchor}
      data-agent-edit={agentBadge ? 'changed' : undefined}
      data-agent-badge={agentBadge}
    >
      <label htmlFor={id}>最低信心</label>
      <input
        id={id}
        type="number"
        min="0"
        max="1"
        step="0.01"
        value={value}
        disabled={disabled}
        onChange={(event) => {
          const next = event.target.valueAsNumber;
          if (Number.isFinite(next) && next >= 0 && next <= 1) onChange(next);
        }}
      />
      <input
        type="range"
        aria-label="最低信心滑桿"
        min="0"
        max="1"
        step="0.01"
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(event.target.valueAsNumber)}
      />
    </div>
  );
}
