'use client';
import { useId } from 'react';

export default function ConfidenceControl({
  value,
  disabled,
  onChange,
}: {
  value: number;
  disabled: boolean;
  onChange: (value: number) => void;
}) {
  const id = useId();
  return (
    <div className="calibration-threshold">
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
