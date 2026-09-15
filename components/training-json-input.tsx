'use client';

import { useRef, useState } from 'react';
import StudioButton from '@/components/studio-button';

type Props = {
  datasetPath: string;
  disabled: boolean;
  onImport: (form: FormData) => Promise<void>;
};

export default function TrainingJsonInput({
  datasetPath,
  disabled,
  onImport,
}: Props) {
  const jsonRef = useRef<HTMLInputElement>(null);
  const folderRef = useRef<HTMLInputElement>(null);
  const [json, setJson] = useState<File | null>(null);
  const [images, setImages] = useState<File[]>([]);
  const [error, setError] = useState('');
  return (
    <div className="training-json-input">
      <input
        ref={jsonRef}
        hidden
        type="file"
        accept=".json,application/json"
        aria-label="訓練資料集 JSON 檔案"
        disabled={disabled}
        onChange={(event) => {
          setJson(event.target.files?.[0] ?? null);
          setImages([]);
          setError('');
          event.target.value = '';
        }}
      />
      <StudioButton
        type="button"
        className="secondary full"
        disabled={disabled}
        onClick={() => jsonRef.current?.click()}
      >
        選擇 JSON 檔案
      </StudioButton>
      {json ? (
        <p>已選取：{json.name}</p>
      ) : (
        datasetPath && <p>目前已設定 JSON 訓練資料集。</p>
      )}
      <input
        ref={folderRef}
        hidden
        type="file"
        multiple
        disabled={disabled}
        aria-label="JSON 圖片資料夾"
        {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
        onChange={(event) => {
          setImages(
            Array.from(event.target.files ?? []).filter((file) =>
              /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(file.name),
            ),
          );
          setError('');
          event.target.value = '';
        }}
      />
      {json && (
        <>
          <StudioButton
            type="button"
            className="secondary full"
            disabled={disabled}
            onClick={() => folderRef.current?.click()}
          >
            選擇圖片資料夾（相對路徑時需要）
          </StudioButton>
          {images.length > 0 && <p>已選取 {images.length} 張圖片。</p>}
          <StudioButton
            type="button"
            className="primary full"
            disabled={disabled}
            onClick={() => {
              if (
                json.size > 2 * 1024 * 1024 ||
                images.length > 10000 ||
                images.reduce((total, file) => total + file.size, json.size) >
                  256 * 1024 * 1024
              ) {
                setError(
                  'JSON 上限 2 MB；圖片最多 10000 張，合計上限 256 MB。',
                );
                return;
              }
              setError('');
              const form = new FormData();
              form.append('file', json);
              for (const file of images)
                form.append(
                  'images',
                  file,
                  file.webkitRelativePath || file.name,
                );
              void onImport(form);
            }}
          >
            匯入 JSON 資料集
          </StudioButton>
        </>
      )}
      {error && (
        <p className="notice error" role="alert">
          {error}
        </p>
      )}
      <small>
        JSON 須包含 samples、image_path、target 與 train／validation 分組。
        相對路徑以 JSON 所在資料夾為根目錄，請一併選取該圖片資料夾；
        若使用工作站上的絕對圖片路徑，只需選擇 JSON。
      </small>
    </div>
  );
}
