# Independent dataset labelling

User request: add Label between Flow and Settings, independent of inspection projects. Upload images or datasets, annotate object boxes or binary normal/anomaly labels, download annotated data.

- Keep the existing charcoal/gold design and navigation; Label works even when there are no projects. Hide project controls on Label and never attach its uploads to workflow image sets.
- Use separate Label API routes, database tables and storage. Support images, directories and ZIP uploads with safe file handling and explicit import feedback.
- Detection annotations store normalized top-left rectangles and stable class IDs; export YOLO class ID / center x / center y / width / height, with class metadata and reviewed empty negatives.
- Binary annotation assigns normal or anomaly; export only reviewed images into the corresponding folders.
- Preserve annotation state on reload, provide save feedback, reject invalid coordinates/classes and prevent accidental loss of edits.

Implementation: backend router and regression tests; frontend workbench and drawing controls; shared types and application navigation integration; isolated API and browser QA; type/lint/build and backend regression checks. No project linkage, automatic training, model invocation or external service is involved.
