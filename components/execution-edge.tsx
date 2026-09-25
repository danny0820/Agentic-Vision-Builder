'use client';

import { useContext } from 'react';
import { BaseEdge, getSmoothStepPath, type EdgeProps } from '@xyflow/react';
import { NodeExecutionContext } from '@/components/inspection-node';

export default function ExecutionEdge({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  markerStart,
  markerEnd,
  style,
  interactionWidth,
  label,
  labelStyle,
  labelShowBg,
  labelBgStyle,
  labelBgPadding,
  labelBgBorderRadius,
}: EdgeProps) {
  const { executingEdgeIds } = useContext(NodeExecutionContext);
  const executing = executingEdgeIds.has(id);
  const [path, labelX, labelY] = getSmoothStepPath({
    sourceX,
    sourceY,
    targetX,
    targetY,
    sourcePosition,
    targetPosition,
  });

  return (
    <>
      <BaseEdge
        id={id}
        path={path}
        labelX={labelX}
        labelY={labelY}
        label={label}
        labelStyle={labelStyle}
        labelShowBg={labelShowBg}
        labelBgStyle={labelBgStyle}
        labelBgPadding={labelBgPadding}
        labelBgBorderRadius={labelBgBorderRadius}
        markerStart={markerStart}
        markerEnd={markerEnd}
        interactionWidth={interactionWidth}
        style={style}
        className={executing ? 'execution-edge-active' : undefined}
      />
      {executing && (
        <g className="execution-edge-packet" aria-hidden="true">
          <circle r="7" className="execution-edge-halo" />
          <circle r="3" className="execution-edge-dot" />
          <animateMotion path={path} dur="1.6s" repeatCount="indefinite" />
        </g>
      )}
    </>
  );
}
