# Workflow Agent implementation plan

Goal: Replace Models and Settings with Agent. Users describe inspection needs or
attach reference images, preview both training and inference workflows, then
apply them to a new or selected project. First providers are OpenAI and Google
Gemini, selected and configured by the user; no local model download is needed.

The existing charcoal/gold design and StudioButton controls remain the UI
foundation. Model weights stay in the training runtime configuration, not this
page. Agent suggestions do not run training or publish inspection versions.

1. Add official API adapters and local key configuration in agent_provider.py.
   Keep credentials out of responses, browser storage, logs and project exports;
   encrypt persistent Windows credentials with DPAPI. Other platforms retain
   submitted keys in memory. Test provider payloads and error handling.
2. Add workflow_agent.py for bounded multimodal planning, optional refinement,
   workflow construction from validated supported settings, and atomic plan
   application. Validate both flows; preserve uploaded project data and history,
   reject active jobs/stale revisions, and invalidate replaced method calibration
   and active selection. Test all three methods, images, invalid responses and
   isolation. No fake successful inference when API unavailable.
3. Add AgentWorkbench with API configuration, prompt/examples/image attachments,
   pending indication, result preview and explicit apply target. Keep unsubmitted
   input across tab changes. Display failures near the action and preserve input.
4. Replace the old settings navigation and obsolete node settings shortcut;
   integrate plan application and reset canvas state. Update documentation.
5. Run backend, TypeScript, lint, build and relevant UI regressions. Use an
   isolated local stub of the official API transport for browser QA when no
   user API credentials are supplied, and state that live provider usage still
   requires the user's key. Never send real user data during verification.

API contract:
- GET/PUT /api/agent/config: AgentConfig; PUT accepts provider/model and optional
  api_key, clear_api_key. Configuration is per provider; switching never reuses
  another provider's key. No editable arbitrary endpoint in this first version. GET accepts provider query for safe per-provider lookup.
- POST /api/agent/test: saved provider configuration, optional expected_provider
  and expected_model; returns {message}. Rejects stale displayed settings.
- POST /api/agent/plans: multipart prompt, method (auto or supported method),
  optional previous_plan_id, expected_provider, expected_model, optional files[]
  (up to 4 images, 8 MB each). Initial and repair requests share one private
  provider configuration snapshot.
- POST /api/agent/plans/{id}/apply: project_id and expected_revision for existing
  target, or name for new target. Returns the normal Project detail response.

Shared TypeScript response types live in lib/agent.ts.

Validation completed: backend 326 passed / 5 skipped; TypeScript, Oxlint,
production build, calibration-rule, node-sidebar and inference-input checks pass.
Isolated browser QA exercised OpenAI text plus image, Gemini image only and
refinement, new/current project apply, both valid flow graphs, stale suggestion
blocking, and quota errors preserving input. Reference images were not imported
into project datasets. Desktop and 390px layouts were inspected; notification
wrapping was repaired. No live external API calls were made.

The handoff to calibration now retains classifier normal classes and detector
classes/count while training preprocessing stays authoritative. A real
TrainingPanel browser fixture verified asynchronous artifact defaults, preserving
edits during the first load and routine refresh, and resetting rules when a new
training artifact arrives. Historical artifact rules remain isolated.
