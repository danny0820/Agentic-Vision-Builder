'use client';

import { useState, type ReactNode, type Ref } from 'react';
import { ChevronDown } from 'lucide-react';

export default function CollapsibleSection({
  title,
  children,
  ref,
}: {
  title: ReactNode;
  children: ReactNode;
  ref?: Ref<HTMLDetailsElement>;
}) {
  const [open, setOpen] = useState(true);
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
