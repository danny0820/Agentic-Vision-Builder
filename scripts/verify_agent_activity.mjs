/** Focused UI-state regression; run: node --experimental-strip-types scripts/verify_agent_activity.mjs */
import assert from 'node:assert/strict';
import {
  agentActivity,
  projectActivities,
  realtimeActivity,
} from '../lib/agent-activity.ts';

const job = {
  id: 'job',
  project_id: 'A',
  method: 'classifier',
  kind: 'training',
  status: 'running',
  stage: 'training',
  epoch: 3,
  progress: 3,
  total: 8,
};
const session = {
  id: 'video',
  project_id: 'A',
  status: 'running',
  processed_frames: 12,
  source: { kind: 'video' },
};
const context = { projectId: 'A', method: 'classifier', job, session };

assert.equal(
  projectActivities({ ...context, projectId: 'B' }).length,
  0,
  'Project switches must hide old job and video activity',
);
assert.equal(
  projectActivities({ ...context, method: 'detector' }).length,
  1,
  'A different model method must not show the old training job',
);
const work = projectActivities(context);
assert.equal(work.length, 2, 'Observed model and video work remain separate');
assert.match(work[0].detail, /3.*8/);
assert.match(work[1].detail, /12/);
assert.equal(
  agentActivity({ phase: 'requesting', configured: true }).phase,
  'requesting',
);
assert.equal(
  work[0].scope,
  '模型工作',
  'Agent generation never renames GPU work as reasoning',
);
assert.equal(
  projectActivities({
    ...context,
    session: null,
    job: { ...job, cancel_requested: true },
  })[0].phase,
  'cancelling',
);
assert.equal(
  projectActivities({
    ...context,
    session: null,
    job: { ...job, status: 'completed' },
  })[0].tone,
  'success',
);
assert.equal(
  realtimeActivity({ ...session, status: 'warming' }).phase,
  'warming',
);
assert.equal(
  realtimeActivity({ ...session, status: 'stopping' }).phase,
  'stopping',
);
assert.equal(
  realtimeActivity({ ...session, status: 'failed', error: 'camera lost' }).tone,
  'error',
);
assert.equal(
  agentActivity({ phase: null, configured: true, error: 'request failed' })
    .tone,
  'error',
);
assert.equal(
  agentActivity({ phase: null, configured: true, awaitingInput: true }).phase,
  'awaiting_input',
);
assert.equal(
  agentActivity({ phase: null, configured: true }).phase,
  'ready',
  'A cleared/aborted request returns to the observable idle state',
);
assert.equal(
  agentActivity({
    phase: 'preparing_context',
    configured: true,
    error: 'old error',
    completed: 'old completion',
    hasPlan: true,
  }).phase,
  'preparing_context',
  'Current work takes precedence over prior outcomes',
);
assert.equal(
  agentActivity({
    phase: null,
    configured: true,
    error: 'failed',
    completed: 'old completion',
    awaitingInput: true,
  }).phase,
  'error',
  'Failure must not look like a previous success or pending question',
);
assert.equal(
  projectActivities({
    ...context,
    session: null,
    job: { ...job, status: 'failed', error: 'GPU error' },
  })[0].tone,
  'error',
);
assert.equal(
  projectActivities({
    ...context,
    session: null,
    job: { ...job, status: 'cancelled' },
  })[0].tone,
  'warning',
);
assert.equal(
  projectActivities({
    ...context,
    session: null,
    job: { ...job, status: 'completed', results: [{ error: 'bad image' }] },
  })[0].tone,
  'warning',
  'Completed batches with failed images must retain a warning',
);
assert.equal(
  realtimeActivity({ ...session, status: 'completed' }).tone,
  'success',
);
assert.equal(
  projectActivities({
    ...context,
    session: null,
    job: { ...job, stage: 'loading_model', epoch: 0 },
  })[0].label,
  '載入訓練模型',
  'The supervised worker loading phase uses its reported stage name',
);
console.log('Agent activity regression: 21 checks passed');
