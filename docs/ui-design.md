# Workstation UI

The dark interface uses six base pigments in `app/globals.css`: ink, graphite,
ivory, champagne, sage, and clay. Derive surfaces and interaction states from
these tokens. Preserve the diagnostic heatmap scale independently of the theme.

- Use `StudioButton` for workstation actions. `primary` identifies the main
  action, `secondary` supports it, `text-button` handles quiet actions, and
  `danger-quiet` identifies removal. Use `busy` for pending actions.
- Keep workflow selection in `WorkflowPresets` and node symbols in `NodeIcon`.
- Show node tools beside the canvas on wide screens and in a horizontal strip
  below 1150px. Stack the editor and inspector below 800px.
- Keep specifications and workflow assistance in disclosures. Keep required
  field labels, model availability, and validation feedback visible.
- Retain keyboard focus, disabled states, reduced-motion support, and dark
  styles for portalled menus and dialogs.

## Visual references

Original implementation informed by the subtle border/highlight treatment in
[Praashoo7's card](https://uiverse.io/Praashoo7/average-mule-31) and the grouped
selection pattern in [kamehame-ha's cards](https://uiverse.io/kamehame-ha/chilly-snake-91).
No component code was copied. Avoid their continuous animations, enlarged hover
scaling, and blur of neighboring content in this inspection workspace.

## Validation

TypeScript and production compilation pass. The new shared components pass
Oxlint. Manual checks cover desktop and 390px layouts, all four workspaces,
dark dropdowns, node selection/output, keyboard template selection, undo,
and canvas overview. Template checks use unsaved drafts only.
