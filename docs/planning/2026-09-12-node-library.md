# Node library and image processing

Extend the current editor without changing its dark theme or the rule that
settings belong to the selected node and image previews appear beside nodes.

## Implementation

- Show every supported node in one grouped library. Keep incompatible entries
  visible with an explanation; saved inference recipes remain immutable.
- Make the three method buttons load the corresponding built-in training
  workflow, including when the current method is selected again. Preserve
  images, model resources, per-method settings, and an undo snapshot.
- Insert compatible nodes into the existing chain and reconnect its edges.
- Add brightness/contrast, denoising, grayscale, and local contrast nodes with
  bounded settings and real OpenCV processing.
- Apply the same ordered processing in training, previews, and inference;
  preserve it in artifact/version recipes and recipe mismatch checks.

## Validation

- Pure frontend checks for catalog completeness, insertion, preset loading,
  and detection of changes to processing settings/order.
- Backend checks for parameter bounds, valid ordering, image output,
  train/inference equivalence, saved recipes, and node execution.
- TypeScript, lint, production build, and relevant Python regression tests.
- Browser checks for loading each preset, adding and configuring a processor,
  running it to an image preview beside the node, and responsive layout.

## Verified behavior

- The browser shows all 25 current node types in five open groups for every
  method. All three presets load, and reloading the selected preset can be undone.
- Adding all four processors and removing a processor passes API graph
  validation. Brightness/contrast preview processed 11 images beside the node;
  the inspector contained no image previews.
- Invalid brightness values, empty numeric input, and even denoise kernels are
  rejected by the form. Desktop, 1000px, and 375px layouts have no horizontal
  page overflow; the node library scrolls within its panel.
- The test project's previous draft, workspaces, and image selections were
  restored after browser checks. Existing images were preserved.
- Editing a saved version restores its processing order and parameters, input
  size, alignment threshold, and optional crop behavior.
