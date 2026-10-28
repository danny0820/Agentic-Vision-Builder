'use client';

import type { Asset, Rect } from '@/lib/inspection';
import {
  isDetectionRoi,
  isLine,
  schemaDefaults,
  type JsonObject,
  type ParameterSchema,
  type PipelineNode,
} from '@/lib/custom-flow';
import ClassificationRuleFields from '@/components/classification-rule-fields';
import DetectionRoiEditor from '@/components/detection-roi-editor';
import LineParameterEditor from '@/components/line-parameter-editor';
import StructuredParameterField from '@/components/structured-parameter-field';

// Parameters an Agent step just changed; `at` restarts the highlight.
export type ParameterFlash = { keys: string[]; at: number };

type Props = {
  node: PipelineNode;
  fields: Record<string, ParameterSchema>;
  params: JsonObject;
  onChange: (params: JsonObject) => void;
  classificationRules: boolean;
  classNames: string[];
  image?: Asset;
  upstreamRoi?: Rect;
  disabled?: boolean;
  scope?: 'all' | 'visual' | 'other' | 'compact' | 'structured';
  flash?: ParameterFlash | null;
};

export function isVisualApplicationField(
  node: PipelineNode,
  key: string,
  schema: ParameterSchema,
) {
  return (
    (node.data.kind === 'detection_roi' && key === 'roi') ||
    schema.type === 'line' ||
    schema.format === 'line'
  );
}

export default function ApplicationParameterFields({
  node,
  fields,
  params,
  onChange,
  classificationRules,
  classNames,
  image,
  upstreamRoi,
  disabled = false,
  scope = 'all',
  flash,
}: Props) {
  return (
    <>
      {classificationRules &&
        (scope === 'all' || scope === 'other' || scope === 'structured') && (
          <ClassificationRuleFields
            params={{ ...schemaDefaults({ properties: fields }), ...params }}
            classNames={classNames}
            onChange={onChange}
          />
        )}
      {Object.entries(fields)
        .filter(
          ([key, schema]) =>
            (!classificationRules ||
              !['routes', 'thresholds', 'default_threshold'].includes(key)) &&
            (scope === 'all' ||
              (scope === 'visual'
                ? isVisualApplicationField(node, key, schema)
                : !isVisualApplicationField(node, key, schema) &&
                  (scope === 'other' ||
                    (schema.type === 'object' || schema.type === 'array') ===
                      (scope === 'structured')))),
        )
        .map(([key, schema]) => {
          const value = params[key] ?? schema.default;
          const change = (next: unknown) =>
            onChange({ ...params, [key]: next });
          const roiField = node.data.kind === 'detection_roi' && key === 'roi';
          const lineField = schema.type === 'line' || schema.format === 'line';
          const complexField =
            schema.type === 'object' || schema.type === 'array';
          const flashed = Boolean(flash?.keys.includes(key));

          return (
            <div
              className={`cf-param${roiField || lineField ? ' cf-param-spatial' : complexField ? ' cf-param-complex' : ''}`}
              key={`${node.id}-${key}`}
              data-agent-anchor={`pipeline.param.${key}`}
              data-agent-changed={flashed || undefined}
            >
              {flashed && flash && (
                <span key={flash.at} className="cf-param-flash" aria-hidden />
              )}
              <label title={schema.description}>{schema.title ?? key}</label>
              {roiField ? (
                <DetectionRoiEditor
                  value={
                    isDetectionRoi(value) ? value : { x: 0, y: 0, w: 1, h: 1 }
                  }
                  onChange={change}
                  image={image}
                  disabled={disabled}
                />
              ) : lineField ? (
                <LineParameterEditor
                  value={
                    isLine(value)
                      ? value
                      : { x1: 0.2, y1: 0.5, x2: 0.8, y2: 0.5 }
                  }
                  onChange={change}
                  image={image}
                  roi={upstreamRoi}
                  directional={Boolean(fields.direction)}
                  disabled={disabled}
                />
              ) : schema.enum ? (
                <select
                  aria-label={schema.title ?? key}
                  value={
                    ['string', 'number', 'boolean'].includes(typeof value)
                      ? String(value as string | number | boolean)
                      : ''
                  }
                  onChange={(event) =>
                    change(
                      schema.enum?.find(
                        (item) => String(item) === event.target.value,
                      ),
                    )
                  }
                >
                  <option value="">請選擇</option>
                  {schema.enum.map((item) => (
                    <option key={String(item)} value={String(item)}>
                      {String(item)}
                    </option>
                  ))}
                </select>
              ) : schema.type === 'boolean' ? (
                <input
                  aria-label={schema.title ?? key}
                  type="checkbox"
                  checked={Boolean(value)}
                  onChange={(event) => change(event.target.checked)}
                />
              ) : ['number', 'integer'].includes(schema.type ?? '') ? (
                <input
                  aria-label={schema.title ?? key}
                  type="number"
                  min={schema.minimum}
                  max={schema.maximum}
                  step={schema.type === 'integer' ? 1 : 'any'}
                  value={typeof value === 'number' ? value : ''}
                  onChange={(event) =>
                    change(
                      event.target.value === ''
                        ? null
                        : Number(event.target.value),
                    )
                  }
                />
              ) : schema.type === 'object' || schema.type === 'array' ? (
                <StructuredParameterField
                  key={`${node.id}-${key}-${node.data.definition_version}`}
                  value={value}
                  schema={schema}
                  label={schema.title ?? key}
                  onChange={change}
                />
              ) : (
                <input
                  aria-label={schema.title ?? key}
                  value={typeof value === 'string' ? value : ''}
                  onChange={(event) => change(event.target.value)}
                />
              )}
            </div>
          );
        })}
    </>
  );
}
