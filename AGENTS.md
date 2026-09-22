# Repository Guidelines

## Project Structure & Module Organization
InspectFlow AI is a local defect-inspection workstation with a React/TypeScript Vinext frontend and FastAPI/SQLite backend.
- `app/` contains pages, layout, and global styles; `components/` contains inspection controls and reusable `ui/` primitives.
- `lib/inspection.ts` defines frontend inspection types; `hooks/` and `lib/utils.ts` provide shared helpers. Static assets live in `public/`.
- `backend/main.py` implements APIs and persistence; `contracts.py` validates workflows; `vision.py` and `supervised.py` implement inference.
- `tests/` contains Python tests; `scripts/launch.py` starts local services. `docs/` contains current guides and the latest validation report; use `README.md` and current code for implemented behavior.
- Runtime images, SQLite records, and caches live in ignored `data/`.

## Build, Test, and Development Commands
Use Python 3.12 and Node.js 22.13+. Run Python commands inside an activated virtual environment.
- `pip install -r requirements.txt` and `npm ci`: install backend and frontend dependencies.
- `python scripts/launch.py`: load `.env` and start both services.
- `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000` and `npm run dev`: start services separately; manually export environment variables first.
- `python -m pytest -q`: run backend tests.
- `npx tsc --noEmit` and `npm run build`: check types and production compilation.
- `npm run lint`: run type-aware Oxlint; `npm run format`: apply Oxfmt formatting.

## Coding Style & Naming Conventions
Follow existing two-space TypeScript/TSX and four-space Python indentation. Oxfmt uses single quotes and an 80-column print width. Use PascalCase React components, kebab-case component filenames, camelCase TypeScript functions, and snake_case Python functions. Keep TypeScript strict; avoid `any`. Use `@/` imports and keep frontend types aligned with backend contracts.

## Testing Guidelines
Use pytest, FastAPI TestClient, `test_*.py` files, and `test_*` functions. Isolate persistence with temporary `INSPECTFLOW_DATA` directories. Cover changed workflow validation, calibration invalidation, coordinates, and failure behavior. No coverage threshold is configured. DINOv3 architecture tests skip without optional model dependencies; synthetic or mocked tests do not establish industrial accuracy. Manually verify UI interactions.

## Commit & Pull Request Guidelines
History currently contains only `init`; no established commit convention exists. Use concise imperative subjects. PRs should explain behavior changes, validation performed, relevant issues, and configuration changes; include screenshots for UI changes.

## Security & Configuration
Keep services on localhost. Never commit `.env`, datasets, or model weights. Load only trusted weights, and report unavailable models explicitly without silently substituting simulated inference.
