export type LabelMode = 'detection' | 'classification' | 'binary';

export type LabelBox = {
  class_id: number;
  x: number;
  y: number;
  w: number;
  h: number;
};

export type LabelImage = {
  id: string;
  name: string;
  width: number;
  height: number;
  url: string;
  boxes: LabelBox[];
  label: 'normal' | 'anomaly' | null;
  class_id?: number | null;
  reviewed: boolean;
};

export type LabelDatasetSummary = {
  id: string;
  name: string;
  mode: LabelMode;
  classes: string[];
  created: number;
  image_count: number;
  labeled_count: number;
};

export type LabelDataset = LabelDatasetSummary & { images: LabelImage[] };
export type LabelUploadResult = LabelDataset & {
  imported: number;
  warnings: string[];
};
