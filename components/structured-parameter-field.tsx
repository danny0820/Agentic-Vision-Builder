'use client';

import { useState } from 'react';
import { Plus, Trash2 } from 'lucide-react';
import type { JsonObject, ParameterSchema } from '@/lib/custom-flow';

function fieldType(schema: ParameterSchema, value: unknown): string {
  return (
    schema.type ??
    (Array.isArray(value)
      ? 'array'
      : value === null || value === undefined
        ? 'string'
        : typeof value)
  );
}

function initialValue(schema: ParameterSchema): unknown {
  if (schema.default !== undefined) return structuredClone(schema.default);
  if (schema.enum?.length) return schema.enum[0];
  if (schema.type === 'object')
    return Object.fromEntries(
      Object.entries(schema.properties ?? {})
        .filter(([, field]) => field.default !== undefined)
        .map(([name, field]) => [name, initialValue(field)]),
    );
  if (schema.type === 'array') return [];
  if (schema.type === 'boolean') return false;
  if (schema.type === 'number' || schema.type === 'integer')
    return schema.minimum ?? 0;
  if (schema.type === 'null') return null;
  return '';
}

/** Edit structured values with ordinary controls; preserve the runtime schema. */
export default function StructuredParameterField({
  value,
  schema,
  label,
  onChange,
}: {
  value: unknown;
  schema: ParameterSchema;
  label: string;
  onChange: (value: unknown) => void;
}) {
  const [newKey, setNewKey] = useState('');
  const [newType, setNewType] = useState('string');
  const [error, setError] = useState('');
  const [lastType, setLastType] = useState(() => fieldType(schema, value));
  const type =
    schema.type ?? (value === undefined ? lastType : fieldType(schema, value));
  if (lastType !== type) setLastType(type);
  if (schema.enum)
    return (
      <select
        aria-label={label}
        value={
          typeof value === 'string' ||
          typeof value === 'number' ||
          typeof value === 'boolean'
            ? String(value)
            : ''
        }
        onChange={(event) =>
          onChange(
            schema.enum?.find((item) => String(item) === event.target.value),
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
    );
  if (type === 'object') {
    const entries: JsonObject =
      value && typeof value === 'object' && !Array.isArray(value)
        ? (value as JsonObject)
        : {};
    const properties = schema.properties ?? {};
    const keys = [
      ...new Set([...Object.keys(properties), ...Object.keys(entries)]),
    ];
    return (
      <fieldset className="cf-structured-fields" aria-label={label}>
        {!keys.length && <small>尚未設定項目。</small>}
        {keys.map((key) => {
          const child = properties[key] ?? {};
          return (
            <div className="cf-structured-item" key={key}>
              <div className="cf-row cf-between">
                <span>{child.title ?? key}</span>
                {!Object.hasOwn(properties, key) && (
                  <button
                    type="button"
                    className="cf-icon-button"
                    aria-label={`刪除 ${label} ${key}`}
                    onClick={() => {
                      const next = { ...entries };
                      delete next[key];
                      onChange(next);
                    }}
                  >
                    <Trash2 size={14} />
                  </button>
                )}
              </div>
              {child.description && <small>{child.description}</small>}
              <StructuredParameterField
                schema={child}
                value={entries[key] ?? child.default}
                label={`${label} ${child.title ?? key}`}
                onChange={(next) => onChange({ ...entries, [key]: next })}
              />
            </div>
          );
        })}
        {schema.additionalProperties !== false && (
          <div className="cf-add-parameter">
            <input
              aria-label={`${label} 新項目名稱`}
              placeholder="項目名稱"
              value={newKey}
              onChange={(event) => {
                setNewKey(event.target.value);
                setError('');
              }}
            />
            <select
              aria-label={`${label} 新項目類型`}
              value={newType}
              onChange={(event) => setNewType(event.target.value)}
            >
              <option value="string">文字</option>
              <option value="number">數字</option>
              <option value="boolean">開關</option>
              <option value="array">清單</option>
              <option value="object">群組</option>
            </select>
            <button
              type="button"
              onClick={() => {
                const key = newKey.trim();
                if (!key || keys.includes(key)) {
                  setError('請輸入不重複的項目名稱。');
                  return;
                }
                onChange({
                  ...entries,
                  [key]: initialValue({ type: newType }),
                });
                setNewKey('');
                setError('');
              }}
            >
              <Plus size={14} /> 新增項目
            </button>
            {error && (
              <small role="alert" className="cf-warning">
                {error}
              </small>
            )}
          </div>
        )}
      </fieldset>
    );
  }
  if (type === 'array') {
    const entries = Array.isArray(value) ? value : [];
    const itemSchema = schema.items ?? {};
    return (
      <fieldset className="cf-structured-fields" aria-label={label}>
        {!entries.length && <small>清單目前沒有項目。</small>}
        {entries.map((item, index) => (
          <div className="cf-structured-item" key={index}>
            <div className="cf-row cf-between">
              <span>項目 {index + 1}</span>
              <button
                type="button"
                className="cf-icon-button"
                aria-label={`刪除 ${label} 項目 ${index + 1}`}
                disabled={
                  entries.length <=
                  (typeof schema.minItems === 'number' ? schema.minItems : 0)
                }
                onClick={() => onChange(entries.filter((_, i) => i !== index))}
              >
                <Trash2 size={14} />
              </button>
            </div>
            <StructuredParameterField
              schema={itemSchema}
              value={item}
              label={`${label} 項目 ${index + 1}`}
              onChange={(next) =>
                onChange(entries.map((old, i) => (i === index ? next : old)))
              }
            />
          </div>
        ))}
        <button
          type="button"
          disabled={
            typeof schema.maxItems === 'number' &&
            entries.length >= schema.maxItems
          }
          onClick={() => onChange([...entries, initialValue(itemSchema)])}
        >
          <Plus size={14} /> 新增清單項目
        </button>
      </fieldset>
    );
  }
  if (type === 'boolean')
    return (
      <input
        aria-label={label}
        type="checkbox"
        checked={value === true}
        onChange={(event) => onChange(event.target.checked)}
      />
    );
  if (type === 'number' || type === 'integer')
    return (
      <input
        aria-label={label}
        type="number"
        min={schema.minimum}
        max={schema.maximum}
        step={type === 'integer' ? 1 : 'any'}
        value={typeof value === 'number' ? value : ''}
        onChange={(event) =>
          onChange(
            event.target.value === '' ? undefined : Number(event.target.value),
          )
        }
      />
    );
  if (type === 'null') return <small>未設定值</small>;
  return (
    <input
      aria-label={label}
      value={typeof value === 'string' ? value : ''}
      onChange={(event) => onChange(event.target.value)}
    />
  );
}
