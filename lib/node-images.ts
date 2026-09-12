import type { Asset, ImageSets, Workspace } from './inspection';

type ImageWorkspace = Pick<Workspace, 'image_sets' | 'image_collections'>;

export function nodeCollections(workspace: ImageWorkspace): ImageSets {
  // Old projects retain their existing stage assignments. An explicit empty
  // collection stays empty, even when a former selection still contains IDs.
  const collections = workspace.image_collections ?? workspace.image_sets;
  return {
    train: [...collections.train],
    calibration: [...collections.calibration],
    test: [...collections.test],
  };
}

export function nodeImages(
  workspace: ImageWorkspace & { images: Asset[] },
  purpose: keyof ImageSets,
): Asset[] {
  const ids = new Set(nodeCollections(workspace)[purpose]);
  return workspace.images.filter((image) => ids.has(image.id));
}

export function registerNodeUpload(
  workspace: ImageWorkspace,
  ids: string[],
  purpose: keyof ImageSets,
) {
  const collections = nodeCollections(workspace);
  collections[purpose] = [...new Set([...collections[purpose], ...ids])];
  return {
    image_collections: collections,
    image_sets: {
      ...workspace.image_sets,
      [purpose]:
        purpose === 'train'
          ? [...collections.train]
          : [...new Set([...workspace.image_sets[purpose], ...ids])],
    },
  };
}
