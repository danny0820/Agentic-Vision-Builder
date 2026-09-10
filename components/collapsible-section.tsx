'use client';

import { useState, type ReactNode } from 'react';
import { ChevronDown } from 'lucide-react';

export default function CollapsibleSection({
  title,
  children,
}: {
  title: ReactNode;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(true);
  return (
    <details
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
