'use client';

import { useEffect, useRef, useState } from 'react';
import { FolderUp } from 'lucide-react';
import CollapsibleSection from '@/components/collapsible-section';
import TrainingJsonInput from '@/components/training-json-input';
import StudioButton from '@/components/studio-button';
import { api, type TrainingConfig } from '@/lib/inspection';

export type ClassificationDataset = {
  id: string;
  name: string;
  image_count: number;
  classes: Record<string, number>;
  split_source?: 'folders' | 'automatic';
  excluded_test_images?: number;
  split_counts?: Record<string, { train: number; validation: number }>;
  train_count?: number | null;
  validation_count?: number | null;
};

type Props = {
  projectId: string;
  config: TrainingConfig;
  disabled: boolean;
  onConfig: (config: TrainingConfig) => void;
  onImport: (files: File[], labels?: File) => Promise<void>;
  onJsonImport: (form: FormData) => Promise<void>;
};

export default function ClassificationDatasetInput({
  projectId,
  config,
  disabled,
  onConfig,
  onImport,
  onJsonImport,
}: Props) {
  const folderRef = useRef<HTMLInputElement>(null);
  const csvRef = useRef<HTMLInputElement>(null);
  const csvFolderRef = useRef<HTMLInputElement>(null);
  const [csvFile, setCsvFile] = useState<File | null>(null);
  const [csvImages, setCsvImages] = useState<File[]>([]);
  const [ratioDraft, setRatioDraft] = useState<string | null>(null);
  const [loaded, setLoaded] = useState<{
    id: string;
    dataset?: ClassificationDataset;
    error?: string;
  } | null>(null);
  const id = config.dataset_id;
  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    void api<ClassificationDataset>(
      `/projects/${projectId}/classification-datasets/${id}`,
      'GET',
      undefined,
      controller.signal,
    ).then(
      (dataset) => {
        if (!controller.signal.aborted) setLoaded({ id, dataset });
      },
      (error: unknown) => {
        if (!controller.signal.aborted)
          setLoaded({
            id,
            error: error instanceof Error ? error.message : String(error),
          });
      },
    );
    return () => controller.abort();
  }, [id, projectId]);
  const dataset = loaded?.id === id ? loaded.dataset : undefined;
  const trainPercent = Math.round(config.train_ratio * 100);
  const rows = Object.entries(dataset?.classes ?? {}).map(([name, count]) => {
    const train =
      dataset?.split_counts?.[name]?.train ??
      Math.min(count - 1, Math.max(1, Math.round(count * config.train_ratio)));
    return {
      name,
      count,
      train,
      validation: dataset?.split_counts?.[name]?.validation ?? count - train,
    };
  });
  const totals = rows.reduce(
    (sum, row) => ({
      train: sum.train + row.train,
      validation: sum.validation + row.validation,
    }),
    { train: 0, validation: 0 },
  );
  return (
    <CollapsibleSection title="分類訓練資料集">
      <input
        ref={folderRef}
        type="file"
        aria-label="選取分類資料集資料夾"
        hidden
        multiple
        disabled={disabled}
        {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
        onChange={(event) => {
          const files = Array.from(event.target.files ?? []);
          event.target.value = '';
          if (files.length) void onImport(files);
        }}
      />
      <StudioButton
        type="button"
        className="primary full"
        disabled={disabled}
        onClick={() => folderRef.current?.click()}
      >
        <FolderUp size={16} />
        {id ? '重新上傳分類資料夾' : '上傳分類資料夾'}
      </StudioButton>
      <CollapsibleSection
        title="其他匯入方式：標註 CSV＋原圖片"
        defaultOpen={false}
      >
        <input
          ref={csvRef}
          type="file"
          accept=".csv,text/csv"
          hidden
          disabled={disabled}
          aria-label="分類標註 CSV"
          onChange={(event) => {
            setCsvFile(event.target.files?.[0] ?? null);
            event.target.value = '';
          }}
        />
        <input
          ref={csvFolderRef}
          type="file"
          hidden
          multiple
          disabled={disabled}
          aria-label="CSV 原圖片資料夾"
          {...({ webkitdirectory: '', directory: '' } as Record<
            string,
            string
          >)}
          onChange={(event) => {
            setCsvImages(Array.from(event.target.files ?? []));
            event.target.value = '';
          }}
        />
        <StudioButton
          className="secondary full"
          disabled={disabled}
          onClick={() => csvRef.current?.click()}
        >
          選擇 labels.csv
        </StudioButton>
        {csvFile && <p>{csvFile.name}</p>}
        <StudioButton
          className="secondary full"
          disabled={disabled}
          onClick={() => csvFolderRef.current?.click()}
        >
          選擇原圖片資料夾
        </StudioButton>
        {csvImages.length > 0 && <p>已選擇 {csvImages.length} 個檔案</p>}
        <StudioButton
          className="primary full"
          disabled={disabled || !csvFile || !csvImages.length}
          onClick={() => {
            if (csvFile) void onImport(csvImages, csvFile);
          }}
        >
          匯入 CSV 分類資料
        </StudioButton>
      </CollapsibleSection>
      {id && !dataset && loaded?.id !== id && <output>正在讀取資料集…</output>}
      {loaded?.id === id && loaded.error && (
        <p role="alert" className="notice error">
          {loaded.error}
        </p>
      )}
      {dataset && (
        <p>
          <strong>{dataset.name}</strong> · {rows.length} 類 ·{' '}
          {dataset.image_count} 張
        </p>
      )}
      {dataset?.split_source === 'folders' && (
        <p className="notice">
          沿用資料夾切分：訓練 {dataset.train_count} 張、驗證{' '}
          {dataset.validation_count} 張，已排除{' '}
          {dataset.excluded_test_images ?? 0} 張測試圖片。
        </p>
      )}
      {(!config.dataset_path || id) && (
        <>
          {dataset?.split_source !== 'folders' && (
            <>
              <label data-agent-anchor="training.field.train_ratio">
                訓練集比例（%）
                <input
                  type="number"
                  min={5}
                  max={95}
                  step={1}
                  value={ratioDraft ?? trainPercent}
                  disabled={disabled}
                  onBlur={() => setRatioDraft(null)}
                  onChange={(event) => {
                    setRatioDraft(event.target.value);
                    const value = event.target.valueAsNumber;
                    if (Number.isInteger(value) && value >= 5 && value <= 95)
                      onConfig({ ...config, train_ratio: value / 100 });
                  }}
                />
              </label>
              <output
                className="classification-dataset-ratio"
                aria-live="polite"
              >
                訓練集 {trainPercent}% ／ 驗證集 {100 - trainPercent}%
              </output>
            </>
          )}
          {rows.length > 0 && (
            <div className="classification-dataset-table">
              <table>
                <caption>各類別切分張數</caption>
                <thead>
                  <tr>
                    <th scope="col">類別</th>
                    <th scope="col">總數</th>
                    <th scope="col">訓練</th>
                    <th scope="col">驗證</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => (
                    <tr key={row.name}>
                      <th scope="row">{row.name}</th>
                      <td>{row.count}</td>
                      <td>{row.train}</td>
                      <td>{row.validation}</td>
                    </tr>
                  ))}
                </tbody>
                <tfoot>
                  <tr>
                    <th scope="row">合計</th>
                    <td>{dataset?.image_count}</td>
                    <td>{totals.train}</td>
                    <td>{totals.validation}</td>
                  </tr>
                </tfoot>
              </table>
            </div>
          )}
        </>
      )}
      <CollapsibleSection
        title="進階：使用既有 JSON 資料集"
        defaultOpen={false}
      >
        <TrainingJsonInput
          datasetPath={config.dataset_path}
          disabled={disabled}
          onImport={onJsonImport}
        />
      </CollapsibleSection>
    </CollapsibleSection>
  );
}
