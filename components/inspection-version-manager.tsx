'use client';
import { useState } from 'react';
import { Trash2 } from 'lucide-react';
import {
  Dialog,
  DialogTrigger,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import StudioButton from '@/components/studio-button';
import type { InspectionVersion } from '@/lib/inspection';
import './inspection-version-manager.css';

type Props = {
  versions: InspectionVersion[];
  activeId?: string;
  disabled: boolean;
  onDelete: (id: string) => Promise<void>;
};

export default function InspectionVersionManager({
  versions,
  activeId,
  disabled,
  onDelete,
}: Props) {
  const [open, setOpen] = useState(false);
  const [pending, setPending] = useState<InspectionVersion | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const locked = disabled || busy;
  return (
    <Dialog
      open={open}
      onOpenChange={(value) => {
        if (busy) return;
        setOpen(value);
        setPending(null);
        setError('');
      }}
    >
      <DialogTrigger
        render={<StudioButton className="secondary" disabled={disabled} />}
      >
        管理版本
      </DialogTrigger>
      <DialogContent
        className="inspection-version-manager"
        showCloseButton={!busy}
      >
        <DialogTitle>
          {pending ? '刪除此檢測版本？' : '管理檢測版本'}
        </DialogTitle>
        <DialogDescription>
          {pending
            ? `「${pending.name}」刪除後將無法再選用。歷史檢測結果與訓練產物會保留。`
            : '管理目前檢測方法的已保存版本。'}
        </DialogDescription>
        {error && (
          <p role="alert" className="notice error">
            {error}
          </p>
        )}
        {pending ? (
          <>
            {pending.id === activeId && (
              <p>此版本目前使用中，刪除後請重新選擇檢測版本。</p>
            )}
            <div className="toolbar">
              <StudioButton
                className="secondary"
                disabled={busy}
                onClick={() => {
                  setPending(null);
                  setError('');
                }}
              >
                取消
              </StudioButton>
              <StudioButton
                className="danger-quiet"
                disabled={locked}
                busy={busy}
                onClick={async () => {
                  setBusy(true);
                  setError('');
                  try {
                    await onDelete(pending.id);
                    setPending(null);
                  } catch (failure) {
                    setError(
                      failure instanceof Error
                        ? failure.message
                        : String(failure),
                    );
                  } finally {
                    setBusy(false);
                  }
                }}
              >
                確認刪除
              </StudioButton>
            </div>
          </>
        ) : (
          <div className="inspection-version-list">
            {!versions.length && <p className="muted">尚無檢測版本。</p>}
            {versions.map((version) => (
              <div className="inspection-version-row" key={version.id}>
                <div>
                  <strong>{version.name}</strong>
                  <small>
                    {new Date(version.created * 1000).toLocaleString()} ·{' '}
                    {version.id.slice(0, 8)}
                    {version.id === activeId ? ' · 使用中' : ''}
                    {version.valid ? '' : ' · 無效'}
                  </small>
                </div>
                <StudioButton
                  className="danger-quiet"
                  aria-label={`刪除版本 ${version.name}`}
                  disabled={locked}
                  onClick={() => {
                    setPending(version);
                    setError('');
                  }}
                >
                  <Trash2 size={16} />
                  刪除
                </StudioButton>
              </div>
            ))}
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}
