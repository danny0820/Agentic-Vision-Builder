import type { ButtonHTMLAttributes } from 'react';
import { LoaderCircle } from 'lucide-react';

type StudioButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  busy?: boolean;
};

export default function StudioButton({
  busy = false,
  disabled,
  className = '',
  children,
  ...props
}: StudioButtonProps) {
  return (
    <button
      {...props}
      className={`studio-button ${className} ${busy ? 'is-loading' : ''}`}
      disabled={disabled || busy}
      aria-busy={busy || undefined}
    >
      {busy && (
        <LoaderCircle className="button-spinner" size={16} aria-hidden />
      )}
      {children}
      {busy && <span className="sr-only">，處理中</span>}
    </button>
  );
}
