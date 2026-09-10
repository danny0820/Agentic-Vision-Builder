import { ArrowUpRight, Check, Scan, Tags, Focus } from 'lucide-react';
import StudioButton from '@/components/studio-button';

const presets = [
  { kind: 'dinov3', title: '異常比對', detail: 'DINOv3', icon: Scan },
  {
    kind: 'classifier',
    title: '影像分類',
    detail: 'Classification',
    icon: Tags,
  },
  { kind: 'detector', title: '物件偵測', detail: 'Detection', icon: Focus },
] as const;

export default function WorkflowPresets({
  selected,
  disabled,
  onSelect,
}: {
  selected?: string;
  disabled: boolean;
  onSelect: (kind: (typeof presets)[number]['kind']) => void;
}) {
  return (
    <section className="workflow-presets" aria-label="套用流程範本">
      {presets.map(({ kind, title, detail, icon: Icon }, index) => (
        <StudioButton
          key={kind}
          className={`workflow-card workflow-card-${kind}`}
          aria-label={`套用${title}流程`}
          aria-pressed={selected === kind}
          disabled={disabled}
          onClick={() => onSelect(kind)}
        >
          <span className="preset-icon">
            <Icon size={24} aria-hidden />
          </span>
          <span className="preset-copy">
            <small>{detail}</small>
            <strong>{title}</strong>
          </span>
          <span className="preset-number" aria-hidden>
            0{index + 1}
          </span>
          <span className="preset-state">
            {selected === kind ? (
              <>
                <Check size={14} aria-hidden />
                目前流程
              </>
            ) : (
              <ArrowUpRight size={18} aria-hidden />
            )}
          </span>
        </StudioButton>
      ))}
    </section>
  );
}
