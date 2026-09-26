'use client';

import { useState, type ReactNode, type Ref } from 'react';
import { ChevronDown } from 'lucide-react';

export default function CollapsibleSection({
  title,
  children,
  ref,
  defaultOpen = true,
}: {
  title: ReactNode;
  children: ReactNode;
  ref?: Ref<HTMLDetailsElement>;
  defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <details
      ref={ref}
      className="collapsible-section"
      open={open}
      onToggle={(event) => setOpen(event.currentTarget.open)}
    >
      <summary>
        <span>{title}</span>
        <ChevronDown size={16} aria-hidden />
      </summary>
      <div className="collapsible-content">{children}</div>
    </details>
  );
}
