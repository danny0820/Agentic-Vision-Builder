# Agent First Workstation Implementation Plan

> **For agentic workers:** Use systematic debugging and focused regression scripts, with independent whole-change review before completion.

**Goal:** Fix the audited defects and make an Agent-guided workflow usable without editing nodes.

**Architecture:** Preserve the canonical project/workflow APIs. Reuse TrainingPanel in a guided task view; retain canvases as advanced editors. Bind application inference to frozen model resources and share validation between manual and Agent paths.

**Tech Stack:** React/TypeScript, Vinext, Python 3.12, FastAPI, Windows LPAC, CUDA.

**Spec:** ../specs/2026-09-26-agent-first-workstation.md

## Constraints and review focus

Keep datasets, secrets and model weights outside Git. Use temporary INSPECTFLOW_DATA directories. Do not weaken sandbox isolation or replace unavailable models with simulation. Review old saved pipelines, project switches during requests, repeated/shape-changing frames, unknown parameters and train/test leakage. User has authorized implementation; parallel independent bug fixes and UI work without further approval loops.

## Tasks

- [x] Windows runtime: reproduce cold rename and held-reader failures; fix ACL publication and progress I/O; verify cold start, private canary, timeout and durable result failures. Owner: fix_windows.
- [x] Application contracts: reproduce preprocessing, missing capabilities, state overflow and frame cache defects; fix backend/pipelines.py, pipeline_runtime.py, application_nodes.py and Agent validation; verify old artifact and new version bindings plus coordinate mappings. Owner: fix_pipeline.
- [x] Input correctness: reproduce resized duplicates, split-folder import and corrupt video acceptance; fix training_data.py, classification_datasets.py and realtime upload; diagnose provider errors with sanitized messages. Owner: fix_data.
- [x] Guided UI: default Agent tab; add components/guided-project.tsx and reuse TrainingPanel callbacks in app/page.tsx; keep task progress visible; apply complete application suggestions without mandatory canvas; hide technical settings; prefer named saved versions in pipeline-workbench.tsx. Owner: root.
- [x] Integration: fresh service startup, focused regression scripts, real model/video replay, browser keyboard/upload/project-switch checks, npx tsc --noEmit, npm run lint, npm run build, npm run build:local. Independent review and fix material findings. Preserve results in data/fixes-2026-09-26 and document remaining external limits.

## Decisions / progress

- Worktree created from current user branch at 6e862ea; base checkout remains intact during validation.
- Regression scripts are used instead of restoring the removed tests/ suite, following AGENTS.md.
- Accuracy will be reported separately from software correctness; tracking parameters are not a substitute for adequate training data.
- Backend evidence is summarized in `docs/agent-first-validation-2026-09-26.md`: 129 ordinary historical checks passed, five former-bug assertions now demonstrate fixed behavior, Windows 7/7 plus timeout, application 16/16, input 6/6, Agent transport 5/5 and schema 4/4. Real 30-epoch CUDA training completed and its unchanged-default 90-frame replay counted three known products. Final UI validation completed: shared canvas animation, 21 activity checks, real 15-epoch UI training, 24 held-out images, real Agent plan/save, and 180-frame video playback. Final types, lint, cloud/local builds and independent review passed. Reviewed sources are synchronized to the unchanged original checkout with SHA-256 verification.
