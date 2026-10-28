'use client';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';

const EMPTY_CHOICE_VALUE = '__inspectflow_empty_choice__';

export function Choice({
  value,
  onChange,
  options,
  label,
  id,
  disabled = false,
  anchor,
}: {
  value: string;
  onChange: (v: string) => void;
  options: { value: string; label: string }[];
  label: string;
  id?: string;
  disabled?: boolean;
  // Agent spotlight target (lib/agent-bridge resolveAgentAnchor).
  anchor?: string;
}) {
  const hasEmptyOption = options.some((option) => option.value === '');
  const normalizedOptions = options.map((option) => ({
    ...option,
    value:
      option.value === '' && hasEmptyOption ? EMPTY_CHOICE_VALUE : option.value,
  }));
  const normalizedValue =
    value === '' && hasEmptyOption ? EMPTY_CHOICE_VALUE : value;

  return (
    <Select
      value={normalizedValue}
      disabled={disabled}
      items={normalizedOptions}
      onValueChange={(v) => {
        if (v !== null) onChange(v === EMPTY_CHOICE_VALUE ? '' : String(v));
      }}
    >
      <SelectTrigger
        id={id}
        aria-label={label}
        className="choice"
        data-agent-anchor={anchor}
      >
        <SelectValue />
      </SelectTrigger>
      <SelectContent
        side="bottom"
        sideOffset={6}
        align="start"
        alignItemWithTrigger={false}
      >
        {normalizedOptions.map((o) => (
          <SelectItem key={o.value} value={o.value}>
            {o.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}
