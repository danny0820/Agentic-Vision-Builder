'use client';
import type { ReactElement } from 'react';
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from '@/components/ui/tooltip';
import { labels, nodeContracts, type Kind } from '@/lib/inspection';

export function NodeDescription({ kind }: { kind: Kind }) {
  const info = nodeContracts[kind];
  return (
    <div className="node-description">
      <p>{info.description}</p>
      <dl>
        <dt>輸入</dt>
        <dd>{info.input}</dd>
        <dt>輸出</dt>
        <dd>{info.output}</dd>
      </dl>
    </div>
  );
}

// Same help card as NodeHelp for nodes outside the inspection contract table,
// such as Application pipeline and custom nodes.
export function HelpTip({
  title,
  description,
  children,
  className,
}: {
  title: string;
  description?: string;
  children: ReactElement;
  className?: string;
}) {
  if (!description) return children;
  return (
    <Tooltip>
      <TooltipTrigger render={<div />} className={className} delay={450}>
        {children}
      </TooltipTrigger>
      <TooltipContent side="right" sideOffset={12} className="node-help-popup">
        <strong>{title}</strong>
        <div className="node-description">
          <p>{description}</p>
        </div>
      </TooltipContent>
    </Tooltip>
  );
}

export default function NodeHelp({
  kind,
  children,
  className,
  unavailableReason,
}: {
  kind: Kind;
  children: ReactElement;
  className?: string;
  unavailableReason?: string | null;
}) {
  return (
    <Tooltip>
      <TooltipTrigger render={<div />} className={className} delay={450}>
        {children}
      </TooltipTrigger>
      <TooltipContent side="right" sideOffset={12} className="node-help-popup">
        <strong>{labels[kind]}</strong>
        <NodeDescription kind={kind} />
        {unavailableReason && <p role="note">{unavailableReason}</p>}
      </TooltipContent>
    </Tooltip>
  );
}
