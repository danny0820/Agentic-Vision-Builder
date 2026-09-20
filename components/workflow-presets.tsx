import { Scan, Tags, Focus } from 'lucide-react';
import StudioButton from '@/components/studio-button';
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from '@/components/ui/tooltip';

const presets = [
  {
    kind: 'patchcore',
    title: '異常檢測',
    icon: Scan,
    tip: '用來找出圖片裡不正常的地方。',
  },
  {
    kind: 'classifier',
    title: '影像分類',
    icon: Tags,
    tip: '用來判斷整張圖片是哪一類。',
  },
  {
    kind: 'detector',
    title: '物件偵測',
    icon: Focus,
    tip: '用來找出圖片裡有哪些物件、在哪裡。',
  },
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
      {presets.map(({ kind, title, icon: Icon, tip }) => (
        <Tooltip key={kind}>
          <TooltipTrigger
            render={
              <StudioButton
                className="workflow-method"
                aria-label={`載入${title}預建流程`}
                aria-pressed={selected === kind}
                disabled={disabled}
                onClick={() => onSelect(kind)}
              />
            }
          >
            <Icon size={16} aria-hidden />
            <span>{title}</span>
          </TooltipTrigger>
          <TooltipContent
            side="bottom"
            sideOffset={10}
            className="navigation-tooltip"
          >
            {tip}
          </TooltipContent>
        </Tooltip>
      ))}
    </section>
  );
}
