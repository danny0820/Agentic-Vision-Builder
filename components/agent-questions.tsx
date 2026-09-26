'use client';
import type { ReactNode } from 'react';
import { Check, Send } from 'lucide-react';
import StudioButton from '@/components/studio-button';
import type { AgentChatReply } from '@/lib/agent';

// Clarifying questions as answer chips plus an optional free-text answer.
// Each answer is either one of the offered options or the typed text.
export default function AgentQuestions({
  turnId,
  questions,
  answers,
  onAnswer,
  onSubmit,
  disabled,
  canSubmit,
  error,
}: {
  turnId: string;
  questions: AgentChatReply['questions'];
  answers: Record<string, string>;
  onAnswer: (questionId: string, answer: string) => void;
  onSubmit: () => void;
  disabled: boolean;
  canSubmit: boolean;
  error?: ReactNode;
}) {
  const answered = questions.filter((question) =>
    answers[question.id]?.trim(),
  ).length;
  return (
    <form
      className="agent-questions"
      onSubmit={(event) => {
        event.preventDefault();
        onSubmit();
      }}
    >
      <header className="agent-questions-heading">
        <h3>請確認 {questions.length} 個問題</h3>
        <span
          className="agent-questions-progress"
          data-complete={answered === questions.length}
        >
          {answered} / {questions.length}
        </span>
      </header>
      {questions.map((question, index) => {
        const answer = answers[question.id] ?? '';
        const custom = question.options.includes(answer) ? '' : answer;
        return (
          <fieldset key={`${turnId}-${question.id}`} disabled={disabled}>
            <legend>
              <span
                className="agent-question-index"
                data-answered={!!answer.trim()}
              >
                {answer.trim() ? (
                  <Check size={12} strokeWidth={3} />
                ) : (
                  index + 1
                )}
              </span>
              {question.question}
            </legend>
            <div className="agent-question-answers">
              {!!question.options.length && (
                <div className="agent-question-options">
                  {question.options.map((option, optionIndex) => (
                    <label className="agent-question-option" key={optionIndex}>
                      <input
                        type="radio"
                        name={`question-${turnId}-${question.id}`}
                        checked={answer === option}
                        onChange={() => onAnswer(question.id, option)}
                      />
                      <span>{option}</span>
                    </label>
                  ))}
                </div>
              )}
              <input
                className="agent-question-other"
                aria-label={`${question.question}：其他回答`}
                value={custom}
                maxLength={600}
                placeholder={
                  question.options.length ? '其他答案…' : '輸入回答…'
                }
                onChange={(event) => onAnswer(question.id, event.target.value)}
              />
            </div>
          </fieldset>
        );
      })}
      {error}
      <StudioButton
        type="submit"
        className="primary agent-questions-submit"
        disabled={disabled || !canSubmit || !answered}
      >
        <Send size={15} />
        送出回答
      </StudioButton>
    </form>
  );
}
