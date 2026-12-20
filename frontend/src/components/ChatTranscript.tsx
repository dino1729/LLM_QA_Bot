import { useLayoutEffect, useRef, type ReactNode } from 'react';
import ReactMarkdown from 'react-markdown';

interface ChatTranscriptProps {
  messages: string[][];
  children?: ReactNode;
  plainText?: boolean;
}

export function ChatTranscript({ messages, children, plainText }: ChatTranscriptProps) {
  const transcriptRef = useRef<HTMLDivElement>(null);
  const followReply = useRef(true);
  const previousCount = useRef(0);

  useLayoutEffect(() => {
    const transcript = transcriptRef.current;
    if (transcript && (followReply.current || messages.length > previousCount.current)) {
      followReply.current = true;
      transcript.scrollTop = transcript.scrollHeight;
    }
    previousCount.current = messages.length;
  }, [messages]);

  return (
    <div
      ref={transcriptRef}
      className="chat-window"
      role="region"
      aria-label="Conversation"
      tabIndex={0}
      onScroll={event => {
        const { scrollHeight, scrollTop, clientHeight } = event.currentTarget;
        followReply.current = scrollHeight - scrollTop - clientHeight < 48;
      }}
    >
      {messages.length === 0 ? children : messages.map(([question, reply], index) => (
        <div className="chat-turn" key={index}>
          <p className="chat-question">{question}</p>
          <div className={`chat-reply prose${plainText ? ' chat-reply-plain' : ''}`}>
            {plainText ? reply : <ReactMarkdown>{reply}</ReactMarkdown>}
          </div>
        </div>
      ))}
    </div>
  );
}
