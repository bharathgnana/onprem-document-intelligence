import { useState, useCallback, useRef, useEffect } from 'react';
import { chatAPI } from '../services/api';
import { Document, DisplayMessage, DocumentConversation, AcronymProcessing } from '../types';
import { useNotification } from '../components/ui/Toast';

export function useChat() {
  const [conversations, setConversations] = useState<Map<number, DocumentConversation>>(new Map());
  const [activeDocId, setActiveDocId] = useState<number | null>(null);
  const [isTyping, setIsTyping] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const notification = useNotification();

  const generateMessageId = () => `msg_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;

  const scrollToBottom = useCallback(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, []);

  useEffect(() => {
    scrollToBottom();
  }, [conversations, activeDocId, scrollToBottom]);

  const activeConversation = activeDocId ? conversations.get(activeDocId) : null;
  const activeDoc = activeConversation?.document || null;
  const messages = activeConversation?.messages || [];
  const openConversations = Array.from(conversations.values());

  const selectDocument = useCallback((doc: Document | null) => {
    // Handle null to go back to selection
    if (!doc) {
      setActiveDocId(null);
      return;
    }
    
    if (conversations.has(doc.id)) {
      setActiveDocId(doc.id);
      return;
    }

    const welcomeMessage: DisplayMessage = {
      id: generateMessageId(),
      role: 'assistant',
      content: `Hello! I'm ready to help you with **${doc.original_filename}**.\n\nYou can:\n- Ask me to **analyze** the document for a complete administrative briefing note\n- Ask **specific questions** about the content\n- Request **clarification** on any administrative procedures, approvals, or action items\n\nWhat would you like to know?`
    };

    const newConversation: DocumentConversation = {
      document: doc,
      messages: [welcomeMessage]
    };

    setConversations(prev => new Map(prev).set(doc.id, newConversation));
    setActiveDocId(doc.id);
  }, [conversations]);

  const closeConversation = useCallback((docId: number) => {
    setConversations(prev => {
      const newConvs = new Map(prev);
      newConvs.delete(docId);
      return newConvs;
    });

    if (activeDocId === docId) {
      const remaining = Array.from(conversations.keys()).filter(id => id !== docId);
      setActiveDocId(remaining.length > 0 ? remaining[0] : null);
    }
  }, [activeDocId, conversations]);

  const sendMessage = useCallback(async (messageText: string) => {
    if (!messageText.trim() || !activeDoc || isTyping) return;

    const userMessage: DisplayMessage = {
      id: generateMessageId(),
      role: 'user',
      content: messageText.trim()
    };

    const loadingMsgId = generateMessageId();
    
    setConversations(prev => {
      const newConvs = new Map(prev);
      const conv = newConvs.get(activeDoc.id);
      if (conv) {
        newConvs.set(activeDoc.id, {
          ...conv,
          messages: [...conv.messages, userMessage, {
            id: loadingMsgId,
            role: 'assistant',
            content: '',
            isLoading: true
          }]
        });
      }
      return newConvs;
    });

    setIsTyping(true);
    setError(null);

    try {
      // Filter out agent messages for history
      const history = messages
        .filter(m => !m.isLoading && m.role !== 'agent')
        .map(m => ({ role: m.role as 'user' | 'assistant', content: m.content }));

      const response = await chatAPI.sendMessage(activeDoc.id, messageText.trim(), history);

      setConversations(prev => {
        const newConvs = new Map(prev);
        const conv = newConvs.get(activeDoc.id);
        if (conv) {
          // Build typed acronym processing if available
          let acronymProcessing: AcronymProcessing | undefined = undefined;
          if (response.acronym_processing) {
            const ap = response.acronym_processing;
            acronymProcessing = {
              enabled: ap.enabled || false,
              query_enhanced: ap.query_enhanced || false,
              acronyms_in_query: ap.acronyms_in_query?.map(a => ({
                acronym: a.acronym,
                expansion: a.expansion,
                category: a.category,
                confidence: a.confidence
              })),
              acronyms_in_response: ap.acronyms_in_response?.map(a => ({
                acronym: a.acronym,
                fullword: a.fullword,
                mentions: a.mentions,
                category: a.category
              })),
              glossary: ap.glossary || '',
              agent_steps: ap.agent_steps?.map(s => ({
                agent: s.agent,
                step: s.step,
                status: (s.status as 'processing' | 'completed' | 'error') || 'completed',
                details: s.details as Record<string, any>,
                duration_ms: s.duration_ms
              }))
            };
          }
          
          newConvs.set(activeDoc.id, {
            ...conv,
            messages: conv.messages.map(m =>
              m.id === loadingMsgId
                ? { 
                    id: m.id, 
                    role: 'assistant' as const, 
                    content: response.response, 
                    isLoading: false,
                    acronymProcessing
                  }
                : m
            )
          });
        }
        return newConvs;
      });
      // Check if this was an analysis request
      const isAnalysis = messageText.toLowerCase().includes('analyze') || 
                         messageText.toLowerCase().includes('analysis') ||
                         messageText.toLowerCase().includes('briefing');
      
      if (isAnalysis) {
        notification.success(
          'Analysis Complete',
          `Document analysis for "${activeDoc.original_filename}" is ready`
        );
      }
    } catch (err: any) {
      setConversations(prev => {
        const newConvs = new Map(prev);
        const conv = newConvs.get(activeDoc.id);
        if (conv) {
          newConvs.set(activeDoc.id, {
            ...conv,
            messages: conv.messages.filter(m => m.id !== loadingMsgId)
          });
        }
        return newConvs;
      });
      const errorMessage = err.response?.data?.detail || 'Failed to get response';
      setError(errorMessage);
      notification.error('Query Failed', errorMessage);
    } finally {
      setIsTyping(false);
    }
  }, [activeDoc, isTyping, messages, notification]);

  const downloadChat = useCallback(() => {
    if (!activeConversation) return;

    const chatContent = activeConversation.messages
      .filter(m => !m.isLoading)
      .map(m => `[${m.role.toUpperCase()}]\n${m.content}`)
      .join('\n\n---\n\n');

    const blob = new Blob([chatContent], { type: 'text/plain' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `chat-${activeConversation.document.original_filename}-${Date.now()}.txt`;
    document.body.appendChild(a);
    a.click();
    window.URL.revokeObjectURL(url);
    document.body.removeChild(a);
  }, [activeConversation]);

  return {
    conversations,
    activeDocId,
    activeDoc,
    activeConversation,
    messages,
    openConversations,
    isTyping,
    error,
    messagesEndRef,
    selectDocument,
    closeConversation,
    sendMessage,
    downloadChat,
    setActiveDocId,
    clearError: () => setError(null),
  };
}

