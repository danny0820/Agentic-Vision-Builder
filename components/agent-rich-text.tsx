import { Fragment, type ReactNode } from 'react';

// Renders the small markdown subset Agent replies use (paragraphs, bullet and
// numbered lists, **bold**, `code`) as React elements; raw HTML never renders.
function inline(text: string) {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).map((part, index) => {
    if (part.length > 4 && part.startsWith('**') && part.endsWith('**'))
      return <strong key={index}>{part.slice(2, -2)}</strong>;
    if (part.length > 2 && part.startsWith('`') && part.endsWith('`'))
      return <code key={index}>{part.slice(1, -1)}</code>;
    return part;
  });
}

export default function AgentRichText({ text }: { text: string }) {
  const blocks: ReactNode[] = [];
  let paragraph: string[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  const flushParagraph = () => {
    if (!paragraph.length) return;
    const lines = paragraph;
    blocks.push(
      <p key={blocks.length}>
        {lines.map((line, index) => (
          <Fragment key={index}>
            {index > 0 && <br />}
            {inline(line)}
          </Fragment>
        ))}
      </p>,
    );
    paragraph = [];
  };
  const flushList = () => {
    if (!list) return;
    const { ordered, items } = list;
    const children = items.map((item, index) => (
      <li key={index}>{inline(item)}</li>
    ));
    blocks.push(
      ordered ? (
        <ol key={blocks.length}>{children}</ol>
      ) : (
        <ul key={blocks.length}>{children}</ul>
      ),
    );
    list = null;
  };
  for (const raw of text.split('\n')) {
    const line = raw.trimEnd();
    const bullet = /^\s*[-*•]\s+(.+)$/.exec(line);
    const numbered = bullet ? null : /^\s*\d+[.、)]\s*(.+)$/.exec(line);
    const item = bullet ?? numbered;
    if (item) {
      flushParagraph();
      const ordered = !!numbered;
      if (list && list.ordered !== ordered) flushList();
      list ??= { ordered, items: [] };
      list.items.push(item[1]);
      continue;
    }
    flushList();
    if (!line.trim()) flushParagraph();
    else paragraph.push(line.replace(/^#{1,6}\s+/, ''));
  }
  flushParagraph();
  flushList();
  return <div className="agent-rich-text">{blocks}</div>;
}
