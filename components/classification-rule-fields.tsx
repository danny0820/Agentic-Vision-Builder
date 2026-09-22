'use client';

import type { JsonObject } from '@/lib/custom-flow';

function object(value: unknown): JsonObject {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as JsonObject)
    : {};
}

export default function ClassificationRuleFields({
  params,
  classNames,
  onChange,
}: {
  params: JsonObject;
  classNames: string[];
  onChange: (params: JsonObject) => void;
}) {
  const routes = object(params.routes);
  const thresholds = object(params.thresholds);
  const labels = [
    ...new Set([
      ...classNames,
      ...Object.keys(routes),
      ...Object.keys(thresholds),
    ]),
  ];
  const defaultThreshold =
    typeof params.default_threshold === 'number'
      ? params.default_threshold
      : 0.8;
  return (
    <section className="cf-classification-rules" aria-label="產品分類規則">
      <h4>產品分類與分流</h4>
      <p className="cf-hint">
        設定每種產品的分流名稱與最低信心。未啟用或信心不足的產品會標示為「待確認」。
      </p>
      <label>
        預設信心門檻（%）
        <input
          type="number"
          min={0}
          max={100}
          step={1}
          value={Number((defaultThreshold * 100).toFixed(4))}
          onChange={(event) => {
            if (event.target.value === '') return;
            const value = Number(event.target.value);
            if (value >= 0 && value <= 100)
              onChange({ ...params, default_threshold: value / 100 });
          }}
        />
      </label>
      {classNames.length > 0 ? (
        <button
          type="button"
          onClick={() =>
            onChange({
              ...params,
              routes: {
                ...Object.fromEntries(classNames.map((name) => [name, name])),
                ...routes,
              },
              thresholds,
              default_threshold: defaultThreshold,
            })
          }
        >
          使用模型類別
        </button>
      ) : (
        <p className="cf-hint">
          請先連接分類模型並選擇模型，這裡會列出該模型的產品類別。
        </p>
      )}
      {classNames.length > 0 && !Object.keys(routes).length && (
        <p className="cf-warning">
          尚未啟用分類分流，可按「使用模型類別」一次帶入。
        </p>
      )}
      {labels.map((label) => {
        const enabled = Object.hasOwn(routes, label);
        const threshold = thresholds[label];
        return (
          <div className="cf-class-rule" key={label}>
            <label className="cf-check-label">
              <input
                type="checkbox"
                aria-label={`啟用 ${label} 分流`}
                checked={enabled}
                onChange={(event) => {
                  const nextRoutes = { ...routes };
                  const nextThresholds = { ...thresholds };
                  if (event.target.checked) nextRoutes[label] = label;
                  else {
                    delete nextRoutes[label];
                    delete nextThresholds[label];
                  }
                  onChange({
                    ...params,
                    routes: nextRoutes,
                    thresholds: nextThresholds,
                  });
                }}
              />
              <strong>{label}</strong>
            </label>
            {!classNames.includes(label) && (
              <small className="cf-warning">
                不在目前上游模型的類別中，請確認模型或停用此項。
              </small>
            )}
            <label>
              分流名稱
              <input
                aria-label={`${label} 分流名稱`}
                disabled={!enabled}
                value={typeof routes[label] === 'string' ? routes[label] : ''}
                placeholder={label}
                onChange={(event) =>
                  onChange({
                    ...params,
                    routes: { ...routes, [label]: event.target.value },
                  })
                }
              />
            </label>
            {enabled &&
              (typeof routes[label] !== 'string' || !routes[label].trim()) && (
                <small className="cf-warning">請填入分流名稱。</small>
              )}
            <label>
              個別信心門檻（%）
              <input
                aria-label={`${label} 信心門檻（%）`}
                type="number"
                min={0}
                max={100}
                step={1}
                disabled={!enabled}
                value={
                  typeof threshold === 'number'
                    ? Number((threshold * 100).toFixed(4))
                    : ''
                }
                placeholder={`使用預設 ${Number((defaultThreshold * 100).toFixed(4))}%`}
                onChange={(event) => {
                  const next = { ...thresholds };
                  if (event.target.value === '') delete next[label];
                  else {
                    const value = Number(event.target.value);
                    if (value < 0 || value > 100) return;
                    next[label] = value / 100;
                  }
                  onChange({ ...params, thresholds: next });
                }}
              />
            </label>
          </div>
        );
      })}
    </section>
  );
}
