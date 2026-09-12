import type { ButtonHTMLAttributes } from 'react';
import StudioButton from '@/components/studio-button';

const variants = {
  default: 'primary',
  outline: 'secondary',
  ghost: 'text-button',
  destructive: 'danger-quiet',
};

export default function LabelButton({
  variant = 'default',
  className = '',
  type = 'button',
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: keyof typeof variants;
}) {
  return (
    <StudioButton
      {...props}
      type={type}
      className={`${variants[variant]} ${className}`}
    />
  );
}
