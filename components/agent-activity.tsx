import { AlertCircle, CheckCircle2, Circle, LoaderCircle } from 'lucide-react';
import type { Activity } from '@/lib/agent-activity';
import './agent-activity.css';

export default function AgentActivity({ activity }: { activity: Activity }) {
  const Icon =
    activity.tone === 'working'
      ? LoaderCircle
      : activity.tone === 'success'
        ? CheckCircle2
        : ['warning', 'error'].includes(activity.tone)
          ? AlertCircle
          : Circle;
  return (
    <div
      className="agent-activity"
      data-tone={activity.tone}
      data-phase={activity.phase}
    >
      <Icon
        size={14}
        aria-hidden
        className={
          activity.tone === 'working' ? 'agent-activity-spinner' : undefined
        }
      />
      <div>
        <span className="agent-activity-label" aria-live="polite">
          {activity.scope} · {activity.label}
        </span>
        {activity.detail && (
          <small title={activity.detail}>{activity.detail}</small>
        )}
      </div>
    </div>
  );
}
