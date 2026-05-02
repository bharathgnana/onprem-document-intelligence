// frontend/src/components/ChatBox.tsx
import React, { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import { Send, Loader2, Bot, User, Copy, Check } from 'lucide-react';
import { useAuth } from '../auth';
import { DisplayMessage } from '../types';

interface ChatBoxProps {
  messages: DisplayMessage[];
  isTyping: boolean;
  onSendMessage: (message: string) => void;
  documentName?: string;
}

export const ChatBox: React.FC<ChatBoxProps> = ({
  messages,
  isTyping,
  onSendMessage,
  documentName = 'Document'
}) => {
  const { user } = useAuth();
  const [input, setInput] = useState('');
  const [error, setError] = useState('');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isTyping]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isTyping) return;

    const message = input.trim();
    setInput('');
    setError('');
    
    try {
      onSendMessage(message);
    } catch (err) {
      setError('Failed to send message. Please try again.');
      console.error('Chat error:', err);
    }
  };

  const copyToClipboard = async (text: string, id: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 2000);
    } catch (err) {
      console.error('Failed to copy text: ', err);
    }
  };

  const formatTimestamp = (timestamp?: string) => {
    const date = timestamp ? new Date(timestamp) : new Date();
    return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  };

  // Quick actions for document analysis
  const quickActions = [
    { icon: '📋', label: 'Full Analysis', action: 'Analyze this document and create a comprehensive administrative briefing note' },
    { icon: '👤', label: 'Approval Authority', action: 'Who needs to approve this document and what is the approval authority required?' },
    { icon: '✅', label: 'Action Items', action: 'What are the main action items and what action is required?' },
    { icon: '📅', label: 'Deadlines & Dates', action: 'What are the important deadlines, submission dates, and response dates mentioned?' },
    { icon: '📝', label: 'Document Details', action: 'What is the document type, reference number, subject, and issuing authority?' },
    { icon: '👥', label: 'Key Personnel', action: 'Who are the originator, addressee, and action officer mentioned in this document?' },
  ];

  return (
    <div className="flex flex-col h-[500px] bg-gray-50 border border-gray-200 rounded-xl shadow-sm overflow-hidden">
      {/* Chat Header - Matching e-commerce style */}
      <div className="bg-gradient-to-r from-blue-600 to-purple-600 text-white px-4 py-3 flex items-center space-x-3">
        <div className="w-8 h-8 bg-white bg-opacity-20 rounded-full flex items-center justify-center">
          <Bot className="w-4 h-4" />
        </div>
        <div className="flex-1 min-w-0">
          <h3 className="font-semibold text-sm">AI Assistant</h3>
          <p className="text-xs text-blue-100 truncate">
            {isTyping ? 'Typing...' : `Analyzing: ${documentName}`}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <div className={`w-2 h-2 rounded-full ${isTyping ? 'bg-green-400 animate-pulse' : 'bg-green-400'}`} />
        </div>
      </div>

      {/* Messages Container */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4 bg-gradient-to-b from-gray-50 to-gray-100">
        {messages.length === 0 && (
          <div className="text-center text-gray-500 py-8">
            <div className="w-14 h-14 bg-gradient-to-r from-blue-500 to-purple-600 rounded-full flex items-center justify-center text-xl text-white mx-auto mb-3 shadow-lg">
              <Bot className="w-6 h-6" />
            </div>
            <h3 className="text-base font-semibold text-gray-700 mb-1">
              Hello! I'm your AI assistant
            </h3>
            <p className="text-sm leading-relaxed max-w-xs mx-auto text-gray-500">
              Ask me questions about the document, request analysis, or get clarification on any findings.
            </p>
          </div>
        )}
        
        {messages.map((message) => {
          const isUser = message.role === 'user';
          const isStreaming = message.isLoading && message.content;
          
          // Skip empty loading messages (show typing indicator instead)
          if (message.isLoading && !message.content) return null;
          
          return (
            <div key={message.id} className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}>
              {!isUser && (
                <div className="mr-2 flex-shrink-0">
                  <div className="w-7 h-7 bg-gradient-to-r from-blue-500 to-purple-600 rounded-full flex items-center justify-center text-white shadow-md">
                    <Bot className="w-3.5 h-3.5" />
                  </div>
                </div>
              )}
              
              <div className={`group relative max-w-[75%] ${isUser ? 'ml-10' : 'mr-10'}`}>
                <div
                  className={`px-3 py-2.5 rounded-2xl shadow-sm relative ${
                    isUser
                      ? 'bg-gradient-to-r from-blue-500 to-blue-600 text-white rounded-br-sm'
                      : 'bg-white text-gray-800 border border-gray-200 rounded-bl-sm'
                  }`}
                >
                  <div className={`prose prose-sm max-w-none ${isUser ? 'prose-invert' : ''}`}>
                    {isUser ? (
                      <p className="mb-0 leading-relaxed text-sm">{message.content}</p>
                    ) : (
                      <>
                        <ReactMarkdown
                          components={{
                            p: ({ children }) => <p className="mb-2 last:mb-0 leading-relaxed text-sm">{children}</p>,
                            h1: ({ children }) => <h1 className="text-base font-bold text-blue-700 mt-3 mb-2">{children}</h1>,
                            h2: ({ children }) => <h2 className="text-sm font-bold text-blue-700 mt-2 mb-1">{children}</h2>,
                            h3: ({ children }) => <h3 className="text-sm font-semibold text-blue-600 mt-2 mb-1">{children}</h3>,
                            strong: ({ children }) => <strong className="font-semibold text-blue-700">{children}</strong>,
                            ul: ({ children }) => <ul className="list-disc list-inside space-y-0.5 my-1.5 text-sm">{children}</ul>,
                            ol: ({ children }) => <ol className="list-decimal list-inside space-y-0.5 my-1.5 text-sm">{children}</ol>,
                            li: ({ children }) => <li className="text-sm leading-relaxed">{children}</li>,
                            code: ({ children, className }) => {
                              const isBlock = className?.includes('language-');
                              return isBlock ? (
                                <pre className="p-2 rounded-lg text-xs font-mono overflow-x-auto bg-gray-100 my-2">
                                  <code>{children}</code>
                                </pre>
                              ) : (
                                <code className="px-1 py-0.5 rounded text-xs font-mono bg-gray-200">{children}</code>
                              );
                            },
                            a: ({ href, children }) => (
                              <a href={href} target="_blank" rel="noopener noreferrer" className="text-blue-600 underline hover:no-underline">
                                {children}
                              </a>
                            ),
                          }}
                        >
                          {message.content}
                        </ReactMarkdown>
                        {/* Streaming cursor */}
                        {isStreaming && (
                          <span className="inline-block w-1.5 h-4 bg-blue-500 animate-pulse ml-0.5 align-middle" />
                        )}
                      </>
                    )}
                  </div>
                  
                  {/* Copy Button - Only show when not streaming */}
                  {!isStreaming && (
                    <button
                      onClick={() => copyToClipboard(message.content, message.id)}
                      className={`absolute top-1 right-1 opacity-0 group-hover:opacity-100 transition-opacity p-1 rounded ${
                        isUser ? 'hover:bg-blue-400/30' : 'hover:bg-gray-100'
                      }`}
                      title="Copy message"
                    >
                      {copiedId === message.id ? (
                        <Check className="w-3 h-3 text-green-500" />
                      ) : (
                        <Copy className={`w-3 h-3 ${isUser ? 'text-white/70' : 'text-gray-400'}`} />
                      )}
                    </button>
                  )}
                </div>
                
                <div className={`text-xs text-gray-400 mt-1 px-1 ${isUser ? 'text-right' : 'text-left'}`}>
                  {isStreaming ? 'Streaming...' : formatTimestamp(message.timestamp)}
                </div>
              </div>
              
              {isUser && (
                <div className="ml-2 flex-shrink-0">
                  <div className="w-7 h-7 bg-gradient-to-r from-green-500 to-emerald-600 rounded-full flex items-center justify-center text-white shadow-md">
                    {user?.username?.[0]?.toUpperCase() || <User className="w-3.5 h-3.5" />}
                  </div>
                </div>
              )}
            </div>
          );
        })}
        
        {/* Typing Indicator - Only show when typing but no content yet */}
        {isTyping && !messages.some(m => m.isLoading && m.content) && (
          <div className="flex justify-start">
            <div className="mr-2 flex-shrink-0">
              <div className="w-7 h-7 bg-gradient-to-r from-blue-500 to-purple-600 rounded-full flex items-center justify-center text-white shadow-md">
                <Bot className="w-3.5 h-3.5" />
              </div>
            </div>
            <div className="bg-white border border-gray-200 px-3 py-2.5 rounded-2xl rounded-bl-sm shadow-sm">
              <div className="flex items-center space-x-1">
                <div className="flex space-x-1">
                  <div className="w-1.5 h-1.5 bg-blue-500 rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
                  <div className="w-1.5 h-1.5 bg-blue-500 rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
                  <div className="w-1.5 h-1.5 bg-blue-500 rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
                </div>
                <span className="text-xs text-gray-500 ml-2">AI is thinking...</span>
              </div>
            </div>
          </div>
        )}
        
        <div ref={messagesEndRef} />
      </div>
      
      {/* Input Form */}
      <form onSubmit={handleSubmit} className="p-3 bg-white border-t border-gray-200">
        {error && (
          <div className="mb-2 p-2 bg-red-100 border border-red-300 text-red-700 rounded-lg text-xs">
            {error}
          </div>
        )}
        
        <div className="flex items-end space-x-2">
          <div className="flex-1 relative">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask about the document..."
              className="w-full px-3 py-2.5 pr-12 border border-gray-300 rounded-2xl focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent disabled:opacity-50 disabled:cursor-not-allowed text-sm"
              disabled={isTyping}
              maxLength={500}
            />
            <div className="absolute bottom-1.5 right-3 text-xs text-gray-400">
              {input.length}/500
            </div>
          </div>
          
          <button
            type="submit"
            disabled={isTyping || !input.trim()}
            className="p-2.5 bg-gradient-to-r from-blue-500 to-blue-600 text-white rounded-2xl hover:from-blue-600 hover:to-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 disabled:opacity-50 disabled:cursor-not-allowed transition-all duration-200 shadow-md"
          >
            {isTyping ? (
              <Loader2 className="w-5 h-5 animate-spin" />
            ) : (
              <Send className="w-5 h-5" />
            )}
          </button>
        </div>
        
        {/* Quick Actions - Matching e-commerce style */}
        {messages.length <= 2 && (
          <div className="mt-2 flex flex-wrap gap-1.5">
            {quickActions.map((qa, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => setInput(qa.action)}
                className="px-2.5 py-1 text-xs bg-gray-100 hover:bg-blue-100 hover:text-blue-700 text-gray-600 rounded-full transition-colors"
                disabled={isTyping}
              >
                {qa.icon} {qa.label}
              </button>
            ))}
          </div>
        )}
      </form>
    </div>
  );
};

export default ChatBox;
