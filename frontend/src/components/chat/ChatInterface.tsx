// BUILD_VERSION: 2026-01-13-v2-agent-messages
import React, { useState, useRef, useCallback } from 'react';
const BUILD_TIMESTAMP = "2026-01-13-agent-messages-v2";
console.log("ChatInterface build:", BUILD_TIMESTAMP);
import ReactMarkdown from 'react-markdown';
import { 
  Send, 
  Loader, 
  Bot, 
  User as UserIcon, 
  Copy, 
  Check,
  MessageSquare
} from 'lucide-react';
import { Document, DisplayMessage } from '../../types';

interface ChatInterfaceProps {
  document: Document;
  messages: DisplayMessage[];
  isTyping: boolean;
  onSendMessage: (message: string) => void;
  messagesEndRef: React.RefObject<HTMLDivElement>;
}

export const ChatInterface: React.FC<ChatInterfaceProps> = ({
  document,
  messages,
  isTyping,
  onSendMessage,
  messagesEndRef,
}) => {
  // Debug: Log when ChatInterface renders (BUILD_STAMP: 20260113-1545)
  console.log('ChatInterface render v2 - messages count:', messages.length, 'last message acronymProcessing:', messages[messages.length - 1]?.acronymProcessing ? 'YES' : 'NO');
  
  const [input, setInput] = useState('');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const maxLength = 1000;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isTyping) return;
    onSendMessage(input.trim());
    setInput('');
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  const copyToClipboard = async (text: string, messageId: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(messageId);
      setTimeout(() => setCopiedId(null), 2000);
    } catch (err) {
      console.error('Failed to copy:', err);
    }
  };

  const formatTimestamp = useCallback((timestamp?: string) => {
    const date = timestamp ? new Date(timestamp) : new Date();
    return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }, []);

  const handleQuickAction = (action: string) => {
    setInput(action);
    inputRef.current?.focus();
  };

  const quickActions = [
    { icon: '📋', label: 'Full Analysis', action: 'Analyze this document and create a comprehensive administrative briefing note' },
    { icon: '👤', label: 'Approval Authority', action: 'Who needs to approve this document and what is the approval authority required?' },
    { icon: '✅', label: 'Action Items', action: 'What are the main action items and what action is required?' },
    { icon: '📅', label: 'Deadlines & Dates', action: 'What are the important deadlines, submission dates, and response dates mentioned?' },
    { icon: '📝', label: 'Document Details', action: 'What is the document type, reference number, subject, and issuing authority?' },
    { icon: '👥', label: 'Key Personnel', action: 'Who are the originator, addressee, and action officer mentioned in this document?' },
  ];

  return (
    <div className="flex flex-col h-[650px] bg-gray-50 border border-gray-200 rounded-xl shadow-sm overflow-hidden">
      {/* Chat Header */}
      <div className="bg-gradient-to-r from-indigo-600 to-purple-600 text-white px-4 py-3 flex items-center space-x-3">
        <div className="w-10 h-10 bg-white bg-opacity-20 rounded-full flex items-center justify-center">
          <Bot className="w-5 h-5" />
        </div>
        <div className="flex-1 min-w-0">
          <h3 className="font-semibold">Document Assistant</h3>
          <p className="text-xs text-indigo-100 truncate">
            {isTyping ? (
              <span className="flex items-center gap-1">
                <span className="relative flex h-2 w-2">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-green-400 opacity-75"></span>
                  <span className="relative inline-flex rounded-full h-2 w-2 bg-green-400"></span>
                </span>
                Analyzing...
              </span>
            ) : (
              <>Chatting about: {document.original_filename}</>
            )}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <div className={`w-2 h-2 rounded-full ${isTyping ? 'bg-yellow-400 animate-pulse' : 'bg-green-400'}`} />
        </div>
      </div>

      {/* Messages Container */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4 bg-gradient-to-b from-gray-50 to-gray-100">
        {messages.length === 0 && (
          <div className="text-center text-gray-500 py-8">
            <div className="w-16 h-16 bg-gradient-to-r from-indigo-500 to-purple-600 rounded-full flex items-center justify-center text-2xl text-white mx-auto mb-4 shadow-lg">
              <MessageSquare className="w-8 h-8" />
            </div>
            <h3 className="text-lg font-semibold text-gray-700 mb-2">
              Ready to assist!
            </h3>
            <p className="text-sm leading-relaxed max-w-sm mx-auto">
              Ask me anything about <strong>{document.original_filename}</strong>. 
              I can analyze content, extract key information, or answer specific questions.
            </p>
          </div>
        )}

        {messages.map((message) => (
          message.role === 'agent' ? (
            <AgentMessageBubble
              key={message.id}
              message={message}
              formatTimestamp={formatTimestamp}
            />
          ) : (
            <MessageBubble
              key={message.id}
              message={message}
              isUser={message.role === 'user'}
              timestamp={message.timestamp}
              formatTimestamp={formatTimestamp}
              onCopy={copyToClipboard}
              isCopied={copiedId === message.id}
            />
          )
        ))}

        {/* Typing Indicator */}
        {isTyping && (
          <div className="flex justify-start">
            <div className="flex items-start gap-3">
              <div className="w-8 h-8 bg-gradient-to-r from-indigo-500 to-purple-600 rounded-full flex items-center justify-center text-white shadow-md flex-shrink-0">
                <Bot className="w-4 h-4" />
              </div>
              <div className="bg-white border border-gray-200 px-4 py-3 rounded-2xl rounded-bl-md shadow-sm">
                <div className="flex items-center space-x-2">
                  <div className="flex space-x-1">
                    <div className="w-2 h-2 bg-indigo-500 rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
                    <div className="w-2 h-2 bg-indigo-500 rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
                    <div className="w-2 h-2 bg-indigo-500 rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
                  </div>
                  <span className="text-xs text-gray-500">AI is thinking...</span>
                </div>
              </div>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Quick Actions - Only show when few messages */}
      {messages.length <= 1 && (
        <div className="px-4 py-2 bg-white border-t border-gray-100">
          <p className="text-xs text-gray-500 mb-2">Quick actions:</p>
          <div className="flex flex-wrap gap-2">
            {quickActions.map((qa, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => handleQuickAction(qa.action)}
                disabled={isTyping}
                className="px-3 py-1.5 text-xs bg-gray-100 hover:bg-indigo-100 hover:text-indigo-700 text-gray-700 rounded-full transition-colors disabled:opacity-50 flex items-center gap-1"
              >
                <span>{qa.icon}</span>
                <span>{qa.label}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Input Form */}
      <form onSubmit={handleSubmit} className="p-4 bg-white border-t border-gray-200">
        <div className="flex items-end space-x-3">
          <div className="flex-1 relative">
            <textarea
              ref={inputRef}
              value={input}
              onChange={(e) => setInput(e.target.value.slice(0, maxLength))}
              onKeyDown={handleKeyDown}
              placeholder="Ask about the document..."
              className="w-full px-4 py-3 pr-16 border border-gray-300 rounded-2xl focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-transparent resize-none disabled:opacity-50 disabled:cursor-not-allowed text-sm"
              disabled={isTyping}
              rows={1}
              style={{ minHeight: '48px', maxHeight: '120px' }}
            />
            <div className="absolute bottom-2 right-3 text-xs text-gray-400">
              {input.length}/{maxLength}
            </div>
          </div>

          <button
            type="submit"
            disabled={isTyping || !input.trim()}
            className="px-5 py-3 bg-gradient-to-r from-indigo-500 to-indigo-600 text-white rounded-2xl hover:from-indigo-600 hover:to-indigo-700 focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:ring-offset-2 disabled:opacity-50 disabled:cursor-not-allowed transition-all duration-200 transform hover:scale-105 active:scale-95 shadow-md"
          >
            {isTyping ? (
              <Loader className="w-5 h-5 animate-spin" />
            ) : (
              <Send className="w-5 h-5" />
            )}
          </button>
        </div>

        <p className="text-xs text-gray-400 mt-2 text-center">
          Press Enter to send • Shift + Enter for new line
        </p>
      </form>
    </div>
  );
};

// Agent Message Bubble Component (for Query Enhancement and Response Normalization agents)
interface AgentMessageBubbleProps {
  message: DisplayMessage;
  formatTimestamp: (timestamp?: string) => string;
}

const AgentMessageBubble: React.FC<AgentMessageBubbleProps> = ({ message, formatTimestamp }) => {
  const isQueryEnhancer = message.agentType === 'query_enhancer';
  
  const bgGradient = isQueryEnhancer 
    ? 'from-amber-50 to-orange-50' 
    : 'from-emerald-50 to-teal-50';
  const borderColor = isQueryEnhancer ? 'border-amber-200' : 'border-emerald-200';
  
  return (
    <div className="flex justify-center my-2">
      <div className={`w-full max-w-[90%] bg-gradient-to-r ${bgGradient} border ${borderColor} rounded-xl shadow-sm p-4`}>
        <div className="prose prose-sm max-w-none">
          <ReactMarkdown>{message.content}</ReactMarkdown>
        </div>
        <div className="text-right mt-2">
          <span className="text-xs text-gray-400">{formatTimestamp(message.timestamp)}</span>
        </div>
      </div>
    </div>
  );
};

// Message Bubble Component
interface MessageBubbleProps {
  message: DisplayMessage;
  isUser: boolean;
  timestamp?: string;
  formatTimestamp: (timestamp?: string) => string;
  onCopy: (text: string, id: string) => void;
  isCopied: boolean;
}

const MessageBubble: React.FC<MessageBubbleProps> = ({
  message,
  isUser,
  timestamp,
  formatTimestamp,
  onCopy,
  isCopied,
}) => {
  // Debug: Log ALL assistant messages BEFORE any early returns
  if (!isUser) {
    console.log('MessageBubble render - isUser:', isUser, 'isLoading:', message.isLoading, 'has acronymProcessing:', !!message.acronymProcessing);
  }

  if (message.isLoading) return null;

  const hasAcronymProcessing = !isUser && 
    message.acronymProcessing?.enabled && 
    (
      (message.acronymProcessing?.agent_steps?.length || 0) > 0 ||
      message.acronymProcessing?.query_enhanced ||
      (message.acronymProcessing?.acronyms_in_query?.length || 0) > 0 ||
      (message.acronymProcessing?.acronyms_in_response?.length || 0) > 0
    );
  
  // Debug logging
  if (!isUser) {
    console.log('MessageBubble hasAcronymProcessing:', hasAcronymProcessing);
  }

  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}>
      {!isUser && (
        <div className="mr-3 flex-shrink-0">
          <div className="w-8 h-8 bg-gradient-to-r from-indigo-500 to-purple-600 rounded-full flex items-center justify-center text-white shadow-md">
            <Bot className="w-4 h-4" />
          </div>
        </div>
      )}

      <div className={`group relative max-w-[80%] ${isUser ? 'ml-12' : 'mr-12'}`}>
        <div
          className={`px-4 py-3 rounded-2xl shadow-sm relative ${
            isUser
              ? 'bg-gradient-to-r from-indigo-500 to-indigo-600 text-white rounded-br-md'
              : 'bg-white text-gray-800 border border-gray-200 rounded-bl-md'
          }`}
        >
          <div className={`prose prose-sm max-w-none ${isUser ? 'prose-invert' : ''}`}>
            {isUser ? (
              <p className="text-sm leading-relaxed m-0">{message.content}</p>
            ) : (
              <ReactMarkdown
                components={{
                  p: ({ children }) => (
                    <p className="mb-2 last:mb-0 leading-relaxed text-sm">{children}</p>
                  ),
                  h1: ({ children }) => (
                    <h1 className="text-lg font-bold text-indigo-700 mt-4 mb-2 border-b border-indigo-200 pb-1">{children}</h1>
                  ),
                  h2: ({ children }) => (
                    <h2 className="text-base font-bold text-indigo-700 mt-3 mb-2">{children}</h2>
                  ),
                  h3: ({ children }) => (
                    <h3 className="text-sm font-bold text-indigo-600 mt-2 mb-1">{children}</h3>
                  ),
                  strong: ({ children }) => (
                    <strong className="font-semibold text-indigo-700">{children}</strong>
                  ),
                  ul: ({ children }) => (
                    <ul className="list-disc list-inside space-y-1 my-2 ml-2">{children}</ul>
                  ),
                  ol: ({ children }) => (
                    <ol className="list-decimal list-inside space-y-1 my-2 ml-2">{children}</ol>
                  ),
                  li: ({ children }) => (
                    <li className="text-sm leading-relaxed">{children}</li>
                  ),
                  code: ({ children, className }) => {
                    const isBlock = className?.includes('language-');
                    return isBlock ? (
                      <pre className="p-3 rounded-lg text-xs font-mono overflow-x-auto bg-gray-100 my-2">
                        <code>{children}</code>
                      </pre>
                    ) : (
                      <code className="px-1 py-0.5 rounded text-xs font-mono bg-gray-200">
                        {children}
                      </code>
                    );
                  },
                  a: ({ href, children }) => (
                    <a
                      href={href}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-indigo-600 underline hover:no-underline"
                    >
                      {children}
                    </a>
                  ),
                  hr: () => <hr className="my-3 border-gray-200" />,
                }}
              >
                {message.content}
              </ReactMarkdown>
            )}
          </div>


          {/* Copy Button */}
          <button
            onClick={() => onCopy(message.content, message.id)}
            className={`absolute top-2 right-2 opacity-0 group-hover:opacity-100 transition-opacity p-1.5 rounded-lg ${
              isUser 
                ? 'hover:bg-indigo-400 hover:bg-opacity-30' 
                : 'hover:bg-gray-100'
            }`}
            title="Copy message"
          >
            {isCopied ? (
              <Check className="w-3.5 h-3.5 text-green-500" />
            ) : (
              <Copy className={`w-3.5 h-3.5 ${isUser ? 'text-white' : 'text-gray-400'}`} />
            )}
          </button>
        </div>

        <div className={`text-xs text-gray-400 mt-1 px-2 ${isUser ? 'text-right' : 'text-left'}`}>
          {formatTimestamp(timestamp)}
        </div>
      </div>

      {isUser && (
        <div className="ml-3 flex-shrink-0">
          <div className="w-8 h-8 bg-gradient-to-r from-emerald-500 to-green-600 rounded-full flex items-center justify-center text-white shadow-md">
            <UserIcon className="w-4 h-4" />
          </div>
        </div>
      )}
    </div>
  );
};

export default ChatInterface;

