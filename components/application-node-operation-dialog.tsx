'use client';

import { useState } from 'react';
import { Maximize2 } from 'lucide-react';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  DialogTrigger,
} from '@/components/ui/dialog';
import StudioButton from '@/components/studio-button';
import ApplicationParameterFields, {
  isVisualApplicationField,
} from '@/components/application-parameter-fields';
import type { Project, Rect } from '@/lib/inspection';
import {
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
};

export default function ApplicationNodeOperationDialog(props: Props) {
  const [open, setOpen] = useState(false);
  const { node, fields } = props;
  const hasVisualField = Object.entries(fields).some(([key, schema]) =>
    isVisualApplicationField(node, key, schema),
  );

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger
        render={
          <StudioButton className="primary full" disabled={props.disabled} />
        }
      >
        <Maximize2 size={16} /> 開啟節點操作
      </DialogTrigger>
      <DialogContent className="cf-workbench application-node-dialog">
        <DialogTitle>
          {node.data.label || pipelineLabels[node.data.kind]} 操作
        </DialogTitle>
        <DialogDescription>
          在此調整節點參數。套用後，請儲存流程以保留變更。
        </DialogDescription>
        {open && (
          <OperationForm
            {...props}
            hasVisualField={hasVisualField}
            close={() => setOpen(false)}
          />
        )}
      </DialogContent>
    </Dialog>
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
                  <small>請選擇與檢測畫面相同視角的影像。</small>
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
        <button type="submit" className="primary" disabled={disabled}>
          套用設定
        </button>
      </div>
    </form>
  );
}
