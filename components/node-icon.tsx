import {
  Image,
  Images,
  Move,
  Crop,
  Sun,
  Waves,
  Contrast,
  ScanLine,
  SlidersHorizontal,
  Scan,
  Layers,
  Gauge,
  CheckCheck,
  Focus,
  Tags,
  Filter,
  ListChecks,
  BadgeCheck,
  Database,
  Cpu,
  GitBranch,
  BookCheck,
} from 'lucide-react';
import type { Kind } from '@/lib/inspection';

const icons = {
  input: Image,
  reference: Images,
  align: Move,
  crop: Crop,
  image_adjust: Sun,
  denoise: Waves,
  grayscale: Contrast,
  clahe: ScanLine,
  preprocess: SlidersHorizontal,
  patchcore: Scan,
  train_input: Images,
  feature_extract: Cpu,
  train_patchcore: Database,
  coreset: GitBranch,
  memory_bank: Database,
  train_classifier: Tags,
  train_detector: Focus,
  validation: BookCheck,
  publish: BadgeCheck,
  pixel_compare: Layers,
  threshold: Gauge,
  result: CheckCheck,
  detector: Focus,
  classifier: Tags,
  detection_filter: Filter,
  detection_decision: ListChecks,
  classification_decision: BadgeCheck,
};

export default function NodeIcon({
  kind,
  size = 18,
}: {
  kind: Kind;
  size?: number;
}) {
  const Icon = icons[kind];
  return <Icon size={size} aria-hidden />;
}
