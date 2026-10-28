import { Scan, Tags, Focus } from 'lucide-react';
import StudioButton from '@/components/studio-button';

const presets = [
  { kind: 'patchcore', title: '異常檢測', icon: Scan },
  { kind: 'classifier', title: '影像分類', icon: Tags },
  { kind: 'detector', title: '物件偵測', icon: Focus },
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
    <section className="workflow-presets" aria-label="預建流程">
      {presets.map(({ kind, title, icon: Icon }) => (
        <StudioButton
          key={kind}
          className="workflow-method"
          aria-label={`載入${title}預建流程`}
          title={`載入${title}預建流程`}
          aria-pressed={selected === kind}
          disabled={disabled}
          data-agent-anchor={`flow.preset.${kind}`}
          onClick={() => onSelect(kind)}
        >
          <Icon size={16} aria-hidden />
          <span>{title}</span>
        </StudioButton>
      ))}
    </section>
  );
}
