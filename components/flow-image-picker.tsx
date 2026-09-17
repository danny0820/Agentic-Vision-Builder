'use client';
import CollapsibleSection from '@/components/collapsible-section';
import type { Asset } from '@/lib/inspection';

export default function FlowImagePicker({
  label,
  images,
  selected,
  onChange,
  disabled,
}: {
  label: string;
  images: Asset[];
  selected: string[];
  onChange: (ids: string[]) => void;
  disabled: boolean;
}) {
  return (
    <div className="flow-image-picker">
      <CollapsibleSection title={`${label} · 已選 ${selected.length} 張`}>
        <div className="toolbar">
          <button
            type="button"
            disabled={disabled || !images.length}
            onClick={() => onChange(images.map((image) => image.id))}
          >
            全選
          </button>
          <button
            type="button"
            disabled={disabled || !selected.length}
            onClick={() => onChange([])}
          >
            清除選取
          </button>
        </div>
        <div className="flow-image-options">
          {images.map((image) => (
            <label className="operation-checkbox" key={image.id}>
              <input
                type="checkbox"
                disabled={disabled}
                checked={selected.includes(image.id)}
                onChange={(event) =>
                  onChange(
                    event.target.checked
                      ? [...selected, image.id]
                      : selected.filter((id) => id !== image.id),
                  )
                }
              />
              <span>{image.name}</span>
            </label>
          ))}
          {!images.length && <p className="muted">請先在流程匯入圖片。</p>}
        </div>
      </CollapsibleSection>
    </div>
  );
}
