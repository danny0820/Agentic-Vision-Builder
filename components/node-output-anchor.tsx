'use client';

import type { CSSProperties, ReactNode } from 'react';
import {
  NodeToolbar,
  Position,
  useInternalNode,
  useStore,
  useViewport,
} from '@xyflow/react';

export default function NodeOutputAnchor({
  nodeId,
  children,
  constrain = false,
}: {
  nodeId: string;
  children: ReactNode;
  constrain?: boolean;
}) {
  const node = useInternalNode(nodeId);
  const { x, y, zoom } = useViewport();
  const width = useStore((state) => state.width);
  const height = useStore((state) => state.height);
  if (!node) return null;
  const center =
    x +
    (node.internals.positionAbsolute.x + (node.measured.width ?? 0) / 2) * zoom;
  const centerY =
    y +
    (node.internals.positionAbsolute.y + (node.measured.height ?? 0) / 2) *
      zoom;
  const left = center > width / 2;
  const availableWidth = left
    ? x + node.internals.positionAbsolute.x * zoom - 24
    : width -
      (x +
        (node.internals.positionAbsolute.x + (node.measured.width ?? 0)) *
          zoom) -
      24;

  return (
    <NodeToolbar
      nodeId={nodeId}
      isVisible
      position={left ? Position.Left : Position.Right}
      style={
        constrain
          ? ({
              '--node-preview-max-width': `${Math.max(120, availableWidth)}px`,
              '--node-preview-max-height': `${Math.max(120, 2 * Math.min(centerY, height - centerY) - 24)}px`,
            } as CSSProperties)
          : undefined
      }
      offset={16}
      align="center"
    >
      {children}
    </NodeToolbar>
  );
}
