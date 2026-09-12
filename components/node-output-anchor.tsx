'use client';

import type { ReactNode } from 'react';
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
}: {
  nodeId: string;
  children: ReactNode;
}) {
  const node = useInternalNode(nodeId);
  const { x, zoom } = useViewport();
  const width = useStore((state) => state.width);
  if (!node) return null;
  const center =
    x +
    (node.internals.positionAbsolute.x + (node.measured.width ?? 0) / 2) * zoom;

  return (
    <NodeToolbar
      nodeId={nodeId}
      isVisible
      position={center > width / 2 ? Position.Left : Position.Right}
      offset={16}
      align="center"
    >
      {children}
    </NodeToolbar>
  );
}
