'use client';

import { useState } from 'react';
import { Maximize2 } from 'lucide-react';
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogTrigger,
} from '@/components/ui/dialog';
import StudioButton from '@/components/studio-button';
import ApplicationParameterFields, {
  isVisualApplicationField,
  type ParameterFlash,
} from '@/components/application-parameter-fields';
import type { Project, Rect } from '@/lib/inspection';
import {
  describePipelineValue,
  pipelineLabels,
  type JsonObject,
  type ParameterSchema,
  type PipelineNode,
} from '@/lib/custom-flow';

type Props = {
  node: PipelineNode;
  fields: Record<string, ParameterSchema>;
  project: Project;
  initialImageId: string;
  classificationRules: boolean;
  classNames: string[];
  upstreamRoi?: Rect;
  disabled: boolean;
  onApply: (params: JsonObject, imageId: string) => void;
  // Parameters an Agent step just changed, highlighted in the summary.
  flash?: ParameterFlash | null;
  // Opening and closing, so Agent steps wait while you edit the node.
  onOpenChange?: (open: boolean) => void;
};

const SUMMARY_LIMIT = 8;

export default function ApplicationNodeOperationDialog(props: Props) {
  const [open, setOpen] = useState(false);
  const { node, fields, flash, onOpenChange } = props;
  const hasVisualField = Object.entries(fields).some(([key, schema]) =>
    isVisualApplicationField(node, key, schema),
  );
  const entries = Object.entries(fields);
  const change = (next: boolean) => {
    setOpen(next);
    onOpenChange?.(next);
  };

  return (
    <>
      <Dialog open={open} onOpenChange={change}>
        <DialogTrigger
          render={
            <StudioButton
              className="primary full"
              disabled={props.disabled}
              data-agent-anchor="pipeline.node-dialog.open"
            />
          }
        >
          <Maximize2 size={16} /> 開啟節點操作
        </DialogTrigger>
        <DialogContent className="cf-workbench application-node-dialog">
          <DialogTitle>
            {node.data.label || pipelineLabels[node.data.kind]} 操作
          </DialogTitle>
          {open && (
            <OperationForm
              {...props}
              hasVisualField={hasVisualField}
              close={() => change(false)}
            />
          )}
        </DialogContent>
      </Dialog>
      {entries.length > 0 && (
        // Current settings at a glance, so edits made outside the dialog
        // (including Agent steps) stay visible in the inspector.
        <dl className="application-node-summary" aria-label="目前節點設定">
          {entries.slice(0, SUMMARY_LIMIT).map(([key, schema]) => {
            const flashed = Boolean(flash?.keys.includes(key));
            return (
              <div
                key={key}
                data-agent-anchor={`pipeline.param.${key}`}
                data-agent-changed={flashed || undefined}
              >
                {flashed && flash && (
                  <span key={flash.at} className="cf-param-flash" aria-hidden />
                )}
                <dt title={schema.description}>{schema.title ?? key}</dt>
                <dd>
                  {describePipelineValue(
                    schema,
                    node.data.params[key] ?? schema.default,
                  )}
                </dd>
              </div>
            );
          })}
          {entries.length > SUMMARY_LIMIT && (
            <div>
              <dt>其他設定</dt>
              <dd>{entries.length - SUMMARY_LIMIT} 項</dd>
            </div>
          )}
        </dl>
      )}
    </>
  );
}

function OperationForm({
  node,
  fields,
  project,
  initialImageId,
  classificationRules,
  classNames,
  upstreamRoi,
  disabled,
  onApply,
  hasVisualField,
  close,
}: Props & { hasVisualField: boolean; close: () => void }) {
  const [draftParams, setDraftParams] = useState<JsonObject>(() =>
    structuredClone(node.data.params),
  );
  // Parameters can change while the dialog is open (an Agent step writes the
  // canvas directly). Adopt them so 套用設定 never restores stale values.
  const [sourceParams, setSourceParams] = useState(node.data.params);
  const [synced, setSynced] = useState(false);
  if (sourceParams !== node.data.params) {
    setSourceParams(node.data.params);
    setDraftParams(structuredClone(node.data.params));
    setSynced(true);
  }
  const [draftImageId, setDraftImageId] = useState(() =>
    project.images.some((image) => image.id === initialImageId)
      ? initialImageId
      : (project.images[0]?.id ?? ''),
  );
  const image = project.images.find((item) => item.id === draftImageId);
  const hasStructuredFields =
    classificationRules ||
    Object.entries(fields).some(
      ([key, schema]) =>
        !isVisualApplicationField(node, key, schema) &&
        (schema.type === 'object' || schema.type === 'array'),
    );

  return (
    <form
      className="application-node-dialog-form"
      onSubmit={(event) => {
        event.preventDefault();
        if (disabled) return;
        onApply(draftParams, draftImageId);
        close();
      }}
    >
      {synced && (
        <output className="cf-hint application-node-dialog-synced">
          Agent 剛更新了這個節點，表單已同步為最新設定。
        </output>
      )}
      <fieldset
        className="cf-fields application-node-dialog-fields"
        disabled={disabled}
      >
        {hasVisualField ? (
          <>
            <div className="application-node-dialog-visual-layout">
              <div className="application-node-dialog-visual">
                <ApplicationParameterFields
                  node={node}
                  fields={fields}
                  params={draftParams}
                  onChange={setDraftParams}
                  classificationRules={classificationRules}
                  classNames={classNames}
                  image={image}
                  upstreamRoi={upstreamRoi}
                  disabled={disabled}
                  scope="visual"
                />
              </div>
              <div className="application-node-dialog-controls">
                <label className="application-node-image-picker">
                  參考影像
                  <select
                    value={draftImageId}
                    onChange={(event) => setDraftImageId(event.target.value)}
                  >
                    <option value="">選擇影像</option>
                    {project.images.map((item) => (
                      <option key={item.id} value={item.id}>
                        {item.name}
                      </option>
                    ))}
                  </select>
                </label>
                <ApplicationParameterFields
                  node={node}
                  fields={fields}
                  params={draftParams}
                  onChange={setDraftParams}
                  classificationRules={classificationRules}
                  classNames={classNames}
                  image={image}
                  upstreamRoi={upstreamRoi}
                  disabled={disabled}
                  scope="compact"
                />
              </div>
            </div>
            {hasStructuredFields && (
              <div className="application-node-dialog-complex">
                <ApplicationParameterFields
                  node={node}
                  fields={fields}
                  params={draftParams}
                  onChange={setDraftParams}
                  classificationRules={classificationRules}
                  classNames={classNames}
                  image={image}
                  upstreamRoi={upstreamRoi}
                  disabled={disabled}
                  scope="structured"
                />
              </div>
            )}
          </>
        ) : (
          <ApplicationParameterFields
            node={node}
            fields={fields}
            params={draftParams}
            onChange={setDraftParams}
            classificationRules={classificationRules}
            classNames={classNames}
            image={image}
            upstreamRoi={upstreamRoi}
            disabled={disabled}
          />
        )}
      </fieldset>
      <div className="cf-row application-node-dialog-footer">
        <button type="button" onClick={close}>
          取消
        </button>
        <button
          type="submit"
          className="primary"
          disabled={disabled}
          data-agent-anchor="pipeline.node-dialog.apply"
        >
          套用設定
        </button>
      </div>
    </form>
  );
}
