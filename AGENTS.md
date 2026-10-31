# Repository Guidelines

## Project Structure & Module Organization
InspectFlow AI is a local defect-inspection workstation with a React/TypeScript Vinext frontend and FastAPI/SQLite backend.
- `app/` contains pages, layout, and global styles; `components/` contains inspection controls and reusable `ui/` primitives.
- `lib/inspection.ts` defines frontend inspection types; `hooks/` and `lib/utils.ts` provide shared helpers. Static assets live in `public/`.
- `backend/main.py` implements APIs and persistence; `contracts.py` validates workflows; `vision.py` and `supervised.py` implement inference.
- The agent (named J.A.R.V.I.S. in the UI, powered by Gemini) runtime is `backend/agent_runs.py` with tools in `backend/agent_tools/`; the browser side is `hooks/use-agent-run.ts` and the command bus `lib/agent-bridge.ts`. Agent tools only read, edit unsaved drafts, start non-persistent compute or switch a saved draft between train/inference view; persistent actions (including thresholds and labels) are handoffs. See `docs/agent-runtime.md`.
- `scripts/launch.py` starts local services. `docs/` contains current guides and historical validation reports; use `README.md` and current code for implemented behavior.
- Runtime images, SQLite records, and caches live in ignored `data/`.

## Build, Test, and Development Commands
Use Python 3.12 and Node.js 22.13+. Run Python commands inside an activated virtual environment.
- `pip install -r requirements.txt` and `npm ci`: install backend and frontend dependencies.
- `python scripts/launch.py`: load `.env` and start both services.
- `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000` and `npm run dev`: start services separately; manually export environment variables first.
- `npx tsc --noEmit` and `npm run build`: check types and production compilation.
- `npm run lint`: run type-aware Oxlint; `npm run format`: apply Oxfmt formatting.

## Coding Style & Naming Conventions
Follow existing two-space TypeScript/TSX and four-space Python indentation. Oxfmt uses single quotes and an 80-column print width. Use PascalCase React components, kebab-case component filenames, camelCase TypeScript functions, and snake_case Python functions. Keep TypeScript strict; avoid `any`. Use `@/` imports and keep frontend types aligned with backend contracts.

## Testing Guidelines
The repository contains only runtime files and guides; the former `tests/` suite was removed. Verify changes with a cold startup, API checks, type checking, linting, and builds. Isolate persistence with temporary `INSPECTFLOW_DATA` directories for manual checks. Synthetic checks do not establish industrial accuracy. Manually verify UI interactions.

## Commit & Pull Request Guidelines
History currently contains only `init`; no established commit convention exists. Use concise imperative subjects. PRs should explain behavior changes, validation performed, relevant issues, and configuration changes; include screenshots for UI changes.

## Security & Configuration
Keep services on localhost. Never commit `.env`, datasets, or model weights. Load only trusted weights, and report unavailable models explicitly without silently substituting simulated inference.
