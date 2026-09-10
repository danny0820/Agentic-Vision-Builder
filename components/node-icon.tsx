import {
  Image,
  Images,
  Move,
  Crop,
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
} from 'lucide-react';
import type { Kind } from '@/lib/inspection';

const icons = {
  input: Image,
  reference: Images,
  align: Move,
  crop: Crop,
  preprocess: SlidersHorizontal,
  dinov3: Scan,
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
