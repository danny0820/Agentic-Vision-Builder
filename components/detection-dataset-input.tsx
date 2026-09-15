'use client';

import { useEffect, useMemo, useRef, useState } from 'react';
import StudioButton from '@/components/studio-button';
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import { api } from '@/lib/inspection';
import {
  datasetIssues,
  datasetStem,
  folderPath,
  imagePattern,
  parseYoloLabel,
  removeDatasetFile,
  removeAllDatasetIssues,
  type DatasetFile,
  type DatasetIssue,
} from '@/lib/detection-dataset-review';

const folderProps = { webkitdirectory: '', directory: '' } as Record<
  string,
  string
>;
const PAGE_SIZE = 20;

function ReviewThumbnail({ entry }: { entry: DatasetFile }) {
  const image = useRef<HTMLImageElement>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const source = URL.createObjectURL(entry.file);
    if (image.current) image.current.src = source;
    return () => URL.revokeObjectURL(source);
  }, [entry.file]);
  return failed ? (
    <span className="muted">無法預覽</span>
  ) : (
    /* eslint-disable-next-line next/no-img-element -- Temporary local upload preview. */
    <img
      ref={image}
      alt={entry.path}
      onError={() => setFailed(true)}
      style={{ width: 96, height: 72, objectFit: 'contain' }}
    />
  );
}

export default function DetectionDatasetInput({
  disabled,
  datasetPath,
  projectId,
  seed,
  onImport,
}: {
  disabled: boolean;
  datasetPath: string;
  projectId: string;
  seed: number;
  onImport: (form: FormData) => Promise<void>;
}) {
  const imageRef = useRef<HTMLInputElement>(null);
  const labelRef = useRef<HTMLInputElement>(null);
  const imageFilesRef = useRef<HTMLInputElement>(null);
  const repairRef = useRef<HTMLInputElement>(null);
  const repairTarget = useRef<DatasetIssue | null>(null);
  const generation = useRef(0);
  const [images, setImages] = useState<DatasetFile[]>([]);
  const [labels, setLabels] = useState<DatasetFile[]>([]);
  const [labelsSelected, setLabelsSelected] = useState(false);
  const [names, setNames] = useState<Record<string, string>>({});
  const [ratio, setRatio] = useState(80);
  const [reading, setReading] = useState(false);
  const [progress, setProgress] = useState('');
  const [error, setError] = useState('');
  const [reviewOpen, setReviewOpen] = useState(false);
  const [page, setPage] = useState(0);
  const issues = useMemo(
    () => datasetIssues(images, labels, labelsSelected),
    [images, labels, labelsSelected],
  );
  const ids = useMemo(
    () =>
      [
        ...new Set(
          labels.flatMap((entry) => (entry.error ? [] : entry.classIds || [])),
        ),
      ].sort((a, b) => Number(a) - Number(b)),
    [labels],
  );
  const paired = images.length > 0 && labelsSelected && issues.length === 0;
  const fixedSplit = images.some((entry) =>
    /^(train|val|valid|validation)\//.test(entry.path),
  );
  const ready =
    paired &&
    ids.length > 0 &&
    ids.length <= 100 &&
    ids.every((id) => names[id]?.trim()) &&
    Number.isFinite(ratio) &&
    ratio >= 5 &&
    ratio <= 95;
  const locked = disabled || reading;
  const pages = Math.max(1, Math.ceil(issues.length / PAGE_SIZE));
  const currentPage = Math.min(page, pages - 1);
  const visibleIssues = issues.slice(
    currentPage * PAGE_SIZE,
    (currentPage + 1) * PAGE_SIZE,
  );

  async function inspect(
    file: File,
    side: 'image' | 'label',
    path = folderPath(file),
  ): Promise<DatasetFile> {
    const entry: DatasetFile = { id: crypto.randomUUID(), path, file };
    try {
      if (side === 'label') {
        if (!/\.txt$/i.test(file.name))
          throw Error('標註格式不支援，請補上 YOLO TXT 檔案。');
        if (file.size > 1024 * 1024) throw Error('標註檔超過 1 MB。');
        const text = new TextDecoder('utf-8', { fatal: true }).decode(
          await file.arrayBuffer(),
        );
        Object.assign(entry, parseYoloLabel(text));
      } else {
        if (!imagePattern.test(file.name))
          throw Error('圖片格式不支援，請使用 PNG、JPEG、WebP、BMP 或 TIFF。');
        if (file.size > 12 * 1024 * 1024) throw Error('圖片超過 12 MB。');
        if (/\.tiff?$/i.test(file.name)) {
          const form = new FormData();
          form.append('file', file);
          await api(
            `/projects/${projectId}/training-image-check`,
            'POST',
            form,
          );
        } else {
          const bitmap = await createImageBitmap(file);
          const pixels = bitmap.width * bitmap.height;
          bitmap.close();
          if (pixels > 16000000) throw Error('圖片超過 1600 萬像素。');
        }
      }
    } catch (cause) {
      entry.error =
        cause instanceof Error &&
        cause.name !== 'InvalidStateError' &&
        cause.name !== 'TypeError'
          ? cause.message
          : side === 'image'
            ? '圖片無法解碼或檔案已損壞。'
            : '標註無法讀取，請使用 UTF-8 TXT 檔案。';
    }
    return entry;
  }

  async function selectFolder(files: File[], side: 'image' | 'label') {
    if (!files.length) return;
    const current = ++generation.current;
    setReading(true);
    setError('');
    setPage(0);
    try {
      if (files.length > 10001)
        throw Error('單次資料夾最多 10000 個檔案，另可附一個 classes.txt。');
      if (files.reduce((sum, file) => sum + file.size, 0) > 256 * 1024 * 1024)
        throw Error('單次資料夾上限 256 MB。');
      let selected = files;
      let classNames: string[] = [];
      if (side === 'label') {
        const classFile = files.find(
          (file) =>
            folderPath(file) === 'classes.txt' &&
            !images.some((entry) => datasetStem(entry.path) === 'classes'),
        );
        if (classFile && classFile.size <= 1024 * 1024) {
          try {
            classNames = new TextDecoder('utf-8', { fatal: true })
              .decode(await classFile.arrayBuffer())
              .replace(/^\uFEFF/, '')
              .trimEnd()
              .split(/\r?\n/);
            selected = files.filter((file) => file !== classFile);
          } catch {
            /* An unreadable metadata file stays in the review list. */
          }
        }
      }
      const checked: DatasetFile[] = [];
      for (const [index, file] of selected.entries()) {
        setProgress(
          `正在檢查${side === 'image' ? '圖片' : '標註'} ${index + 1}／${selected.length}…`,
        );
        checked.push(await inspect(file, side));
        if (current !== generation.current) return;
      }
      const nextImages = side === 'image' ? checked : images;
      const nextLabels = side === 'image' ? [] : checked;
      setImages(nextImages);
      setLabels(nextLabels);
      setLabelsSelected(side === 'label');
      setNames(
        side === 'image'
          ? {}
          : Object.fromEntries(
              classNames.map((name, id) => [String(id), name.trim()]),
            ),
      );
      if (datasetIssues(nextImages, nextLabels, side === 'label').length)
        setReviewOpen(true);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      if (current === generation.current) {
        setReading(false);
        setProgress('');
      }
    }
  }

  function removeIssue(issue: DatasetIssue) {
    const next = removeDatasetFile(images, labels, issue);
    setImages(next.images);
    setLabels(next.labels);
    setError('');
  }
  async function repair(file: File, issue: DatasetIssue) {
    setReading(true);
    setError('');
    try {
      const stem = datasetStem(issue.entry.path);
      const extension = file.name.match(/\.[^.]+$/)?.[0] || '';
      const path = stem + (issue.repair === 'label' ? '.txt' : extension);
      const checked = await inspect(file, issue.repair, path);
      if (issue.repair === 'label')
        setLabels((previous) => [
          ...previous.filter((entry) => entry.id !== issue.entry.id),
          checked,
        ]);
      else
        setImages((previous) => [
          ...previous.filter((entry) => entry.id !== issue.entry.id),
          checked,
        ]);
    } finally {
      setReading(false);
    }
  }

  return (
    <div className="detection-dataset-input">
      {datasetPath && (
        <p className="muted">已設定訓練資料集；完成新的上傳後才會替換。</p>
      )}
      <p>
        <strong>1. 選擇圖片資料夾</strong>
      </p>
      <input
        ref={imageRef}
        type="file"
        hidden
        multiple
        {...folderProps}
        aria-label="偵測訓練圖片資料夾"
        disabled={locked}
        onChange={(event) => {
          const files = Array.from(event.target.files || []);
          event.target.value = '';
          void selectFolder(files, 'image');
        }}
      />
      <StudioButton
        className="secondary full"
        disabled={locked}
        onClick={() => imageRef.current?.click()}
      >
        選擇圖片資料夾
      </StudioButton>
      <input
        ref={imageFilesRef}
        type="file"
        hidden
        multiple
        accept=".png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
        aria-label="偵測訓練圖片檔案"
        disabled={locked}
        onChange={(event) => {
          const files = Array.from(event.target.files || []);
          event.target.value = '';
          void selectFolder(files, 'image');
        }}
      />
      <StudioButton
        className="secondary full"
        disabled={locked}
        onClick={() => imageFilesRef.current?.click()}
      >
        選擇圖片檔案
      </StudioButton>
      {!!images.length && <p>已選取 {images.length} 張訓練圖片。</p>}
      <p>
        <strong>2. 選擇 label 標註資料夾</strong>
      </p>
      <input
        ref={labelRef}
        type="file"
        hidden
        multiple
        {...folderProps}
        aria-label="偵測訓練 label 資料夾"
        disabled={locked || !images.length}
        onChange={(event) => {
          const files = Array.from(event.target.files || []);
          event.target.value = '';
          void selectFolder(files, 'label');
        }}
      />
      <StudioButton
        className="secondary full"
        disabled={locked || !images.length}
        onClick={() => labelRef.current?.click()}
      >
        選擇 label 資料夾
      </StudioButton>
      <p className="muted">
        圖片與 TXT 須同名、子資料夾結構一致；無物件圖片請提供空白
        TXT。發現問題時會開啟檢查視窗。
      </p>
      {reading && <output>{progress || '正在重新檢查檔案…'}</output>}
      {labelsSelected && <p>已選取 {labels.length} 個標註檔。</p>}
      {(images.length > 0 || labels.length > 0) && (
        <StudioButton
          className="secondary full"
          disabled={locked}
          onClick={() => {
            setReviewOpen(true);
            setPage(0);
          }}
        >
          檢查資料（{issues.length} 個問題）
        </StudioButton>
      )}
      {paired && (
        <>
          <p>
            <strong>3. 確認類別並上傳</strong>
          </p>
          <p>已配對 {images.length} 張圖片與標註。</p>
          <p className="muted">
            依類別編號填寫名稱；標註資料夾內的 classes.txt 可自動帶入。
          </p>
          {ids.length === 0 && (
            <p role="alert">資料集至少需要一個有物件框的標註。</p>
          )}
          {ids.length > 100 && <p role="alert">最多支援 100 個類別。</p>}
          {ids.map((id) => (
            <label key={id}>
              類別 {id} 名稱
              <input
                required
                maxLength={200}
                value={names[id] || ''}
                disabled={locked}
                onChange={(event) =>
                  setNames({ ...names, [id]: event.target.value })
                }
              />
            </label>
          ))}
          {fixedSplit ? (
            <p className="muted">沿用圖片的 train／val 分組。</p>
          ) : (
            <label>
              訓練集比例（%）
              <input
                type="number"
                min={5}
                max={95}
                value={Number.isNaN(ratio) ? '' : ratio}
                disabled={locked}
                onChange={(event) => setRatio(event.target.valueAsNumber)}
              />
              <small>
                其餘作為驗證集；保留各類別，實際比例可能因圖片數量調整。
              </small>
            </label>
          )}
          <StudioButton
            className="primary full"
            disabled={locked || !ready}
            onClick={() => {
              if (
                images.length > 10000 ||
                labels.length > 10000 ||
                [...images, ...labels].reduce(
                  (sum, entry) => sum + entry.file.size,
                  0,
                ) >
                  256 * 1024 * 1024
              ) {
                setError('圖片最多 10000 張，圖片與標註合計上限 256 MB。');
                return;
              }
              if (
                new Set(ids.map((id) => names[id].trim())).size !== ids.length
              ) {
                setError('不同類別編號請填寫不同名稱。');
                return;
              }
              setError('');
              const form = new FormData();
              form.append('format', 'yolo_folders');
              form.append(
                'class_names',
                JSON.stringify(
                  Object.fromEntries(ids.map((id) => [id, names[id]])),
                ),
              );
              form.append('train_ratio', String(ratio / 100));
              form.append('seed', String(seed));
              for (const entry of images)
                form.append('images', entry.file, `images/${entry.path}`);
              for (const entry of labels)
                form.append('labels', entry.file, `labels/${entry.path}`);
              void onImport(form);
            }}
          >
            確認並上傳訓練資料集
          </StudioButton>
        </>
      )}
      {error && (
        <p className="notice error" role="alert">
          {error}
        </p>
      )}
      <Dialog
        open={reviewOpen}
        onOpenChange={(open) => {
          if (!locked) setReviewOpen(open);
        }}
      >
        <DialogContent
          style={{
            width: 'min(1000px, calc(100vw - 32px))',
            maxWidth: 'none',
            maxHeight: '90vh',
          }}
        >
          <DialogTitle>訓練資料檢查</DialogTitle>
          <DialogDescription>
            檢查到 {issues.length}{' '}
            個問題。可補選檔案或移除這組資料；移除只影響本次上傳清單，不會刪除電腦原檔或已上傳資料。補選檔案會配對至該列的圖片／標註。
          </DialogDescription>
          <input
            ref={repairRef}
            type="file"
            hidden
            aria-label="補上或替換資料檔案"
            disabled={locked}
            onChange={(event) => {
              const file = event.target.files?.[0];
              const target = repairTarget.current;
              event.target.value = '';
              if (file && target) void repair(file, target);
            }}
          />
          <div style={{ overflow: 'auto', maxHeight: '58vh' }}>
            {issues.length ? (
              <table style={{ width: '100%' }}>
                <thead>
                  <tr>
                    <th>圖片</th>
                    <th>檔案與問題</th>
                    <th>處理方式</th>
                  </tr>
                </thead>
                <tbody>
                  {visibleIssues.map((issue) => {
                    const preview =
                      issue.side === 'image'
                        ? issue.entry
                        : images.find(
                            (entry) =>
                              datasetStem(entry.path) ===
                              datasetStem(issue.entry.path),
                          );
                    return (
                      <tr key={issue.id}>
                        <td>
                          {preview ? (
                            <ReviewThumbnail key={preview.id} entry={preview} />
                          ) : (
                            '無對應圖片'
                          )}
                        </td>
                        <td style={{ overflowWrap: 'anywhere' }}>
                          <strong>{issue.entry.path}</strong>
                          <p>{issue.reason}</p>
                        </td>
                        <td aria-label={`處理 ${issue.entry.path}`}>
                          <div
                            style={{
                              display: 'flex',
                              gap: 8,
                              flexWrap: 'wrap',
                            }}
                          >
                            <StudioButton
                              className="secondary"
                              disabled={locked}
                              onClick={() => {
                                repairTarget.current = issue;
                                if (repairRef.current) {
                                  repairRef.current.accept =
                                    issue.repair === 'label'
                                      ? '.txt'
                                      : '.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff';
                                  repairRef.current.click();
                                }
                              }}
                            >
                              {issue.repair === 'label'
                                ? '補上／替換 label'
                                : '補上／替換圖片'}
                            </StudioButton>
                            <StudioButton
                              className="danger-quiet"
                              disabled={locked}
                              onClick={() => removeIssue(issue)}
                            >
                              從本次上傳移除
                            </StudioButton>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            ) : (
              <output>
                {!images.length
                  ? '目前沒有待上傳圖片，請關閉視窗後選取圖片。'
                  : !labelsSelected
                    ? '圖片格式檢查完成，請繼續選取 label 資料夾。'
                    : '問題已全部處理完成，可以繼續確認類別與上傳。'}
              </output>
            )}
          </div>
          {pages > 1 && (
            <div className="toolbar">
              <StudioButton
                disabled={locked || currentPage === 0}
                onClick={() => setPage(currentPage - 1)}
              >
                上一頁
              </StudioButton>
              <span>
                {currentPage + 1}／{pages} 頁，共 {issues.length} 筆
              </span>
              <StudioButton
                disabled={locked || currentPage >= pages - 1}
                onClick={() => setPage(currentPage + 1)}
              >
                下一頁
              </StudioButton>
            </div>
          )}
          {reading && <output>正在重新檢查檔案…</output>}
          <div className="toolbar">
            <StudioButton
              className="danger-quiet"
              disabled={locked || issues.length === 0}
              title="移除所有頁面的問題資料及其配對檔案；只影響本次上傳清單"
              onClick={() => {
                const next = removeAllDatasetIssues(images, labels, issues);
                setImages(next.images);
                setLabels(next.labels);
                setError('');
                setPage(0);
              }}
            >
              一鍵移除全部問題資料
            </StudioButton>
            <StudioButton
              className="secondary"
              disabled={locked}
              onClick={() => setReviewOpen(false)}
            >
              稍後處理
            </StudioButton>
            <StudioButton
              className="primary"
              disabled={locked || issues.length > 0}
              onClick={() => setReviewOpen(false)}
            >
              完成檢查
            </StudioButton>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
