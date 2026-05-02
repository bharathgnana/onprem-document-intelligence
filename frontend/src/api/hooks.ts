// frontend/src/api/hooks.ts
import { useState, useEffect, useCallback, useRef } from 'react';
import api from './axios';
import { Document, Stats, DisplayMessage, DocumentConversation, Case, CaseConversation, AcronymProcessing } from '../types';
import { useNotificationSafe } from '../components/ui/Toast';

// ==================== useChat Hook ====================
export const useChat = () => {
  const [conversations, setConversations] = useState<Map<number, DocumentConversation>>(new Map());
  const [activeDocId, setActiveDocId] = useState<number | null>(null);
  const [isTyping, setIsTyping] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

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

  // Debug: Log when messages change
  useEffect(() => {
    if (messages.length > 0) {
      const lastMsg = messages[messages.length - 1];
      console.log('useChat messages updated - last message has acronymProcessing:', !!lastMsg.acronymProcessing, lastMsg);
    }
  }, [messages]);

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
      content: messageText.trim(),
      timestamp: new Date().toISOString()
    };

    const assistantMsgId = generateMessageId();
    
    setConversations(prev => {
      const newConvs = new Map(prev);
      const conv = newConvs.get(activeDoc.id);
      if (conv) {
        newConvs.set(activeDoc.id, {
          ...conv,
          messages: [...conv.messages, userMessage, {
            id: assistantMsgId,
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
      // Filter out agent messages and loading messages for history
      const history = messages
        .filter(m => !m.isLoading && m.role !== 'agent')
        .map(m => ({ role: m.role as 'user' | 'assistant', content: m.content }));

      const token = localStorage.getItem('auth-token');
      const API_BASE_URL = import.meta.env.VITE_API_URL || '/api';
      
      // Use streaming endpoint
      const response = await fetch(`${API_BASE_URL}/chat/stream`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${token}`
        },
        body: JSON.stringify({
          document_id: activeDoc.id,
          message: messageText.trim(),
          conversation_history: history,
        })
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const reader = response.body?.getReader();
      const decoder = new TextDecoder();
      let accumulatedContent = '';

      if (reader) {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          
          const chunk = decoder.decode(value, { stream: true });
          const lines = chunk.split('\n');
          
          for (const line of lines) {
            if (line.startsWith('data: ')) {
              const data = line.slice(6).trim();
              
              if (data === '[DONE]') {
                // Stream complete
                break;
              }
              
              if (data.startsWith('[ERROR:')) {
                throw new Error(data);
              }
              
              // Parse JSON encoded chunk to preserve newlines
              try {
                const parsed = JSON.parse(data);
                accumulatedContent += parsed.text || '';
              } catch {
                // Fallback for non-JSON data
                accumulatedContent += data;
              }
              
              // Update the message with accumulated content
              setConversations(prev => {
                const newConvs = new Map(prev);
                const conv = newConvs.get(activeDoc.id);
                if (conv) {
                  newConvs.set(activeDoc.id, {
                    ...conv,
                    messages: conv.messages.map(m =>
                      m.id === assistantMsgId
                        ? { 
                            ...m,
                            content: accumulatedContent,
                            isLoading: true // Keep loading while streaming
                          }
                        : m
                    )
                  });
                }
                return newConvs;
              });
            }
          }
        }
      }

      // Extract acronym processing data if present
      let displayContent = accumulatedContent;
      let acronymProcessing: AcronymProcessing | undefined = undefined;
      
      // Debug: Log the accumulated content to check if acronym data is present
      console.log('Accumulated content length:', accumulatedContent.length);
      console.log('Contains ACRONYM_DATA:', accumulatedContent.includes('<!--ACRONYM_DATA:'));
      
      // Use a more robust regex that works across all browsers
      // The [\s\S] pattern matches any character including newlines (alternative to 's' flag)
      const acronymMatch = accumulatedContent.match(/<!--ACRONYM_DATA:([\s\S]*?)-->/);
      console.log('Acronym match result:', acronymMatch ? 'Found' : 'Not found');
      if (acronymMatch) {
        console.log('Acronym data extracted, length:', acronymMatch[1]?.length);
        try {
          const acronymJson = JSON.parse(acronymMatch[1]);
          if (acronymJson.type === 'acronym_processing' && acronymJson.data) {
            const ap = acronymJson.data;
            acronymProcessing = {
              enabled: ap.enabled || false,
              query_enhanced: ap.query_enhanced || false,
              original_query: ap.original_query || '',
              enhanced_query: ap.enhanced_query || '',
              acronyms_in_query: ap.acronyms_in_query?.map((a: any) => ({
                acronym: a.acronym,
                expansion: a.expansion,
                category: a.category,
                confidence: a.confidence
              })),
              acronyms_in_response: ap.acronyms_in_response?.map((a: any) => ({
                acronym: a.acronym,
                fullword: a.fullword,
                mentions: a.mentions,
                category: a.category
              })),
              glossary: ap.glossary || '',
              agent_steps: ap.agent_steps?.map((s: any) => ({
                agent: s.agent,
                step: s.step,
                status: (s.status as 'processing' | 'completed' | 'error') || 'completed',
                details: s.details as Record<string, any>,
                duration_ms: s.duration_ms
              }))
            };
            console.log('Parsed acronym processing:', acronymProcessing);
          }
          // Remove the acronym data comment from display (using [\s\S] for cross-browser compatibility)
          displayContent = accumulatedContent.replace(/\n*<!--ACRONYM_DATA:[\s\S]*?-->/, '');
        } catch (e) {
          console.warn('Failed to parse acronym data:', e);
        }
      }

      // Mark message as complete and create separate agent messages
      console.log('Setting final message state with acronymProcessing:', acronymProcessing ? 'YES' : 'NO', acronymProcessing);
      setConversations(prev => {
        const newConvs = new Map(prev);
        const conv = newConvs.get(activeDoc.id);
        if (conv) {
          const newMessages: DisplayMessage[] = [];
          
          // Build the new message list
          for (const m of conv.messages) {
            if (m.id === assistantMsgId) {
              // Insert Query Enhancement Agent message BEFORE assistant response
              if (acronymProcessing?.query_enhanced && acronymProcessing?.original_query && acronymProcessing?.enhanced_query) {
                const acronymsList = acronymProcessing.acronyms_in_query?.map(a => 
                  `**${a.acronym}** → ${a.expansion || a.fullword || ''}`
                ).join(', ') || '';
                
                newMessages.push({
                  id: `${assistantMsgId}_agent_query`,
                  role: 'agent',
                  content: `🔍 **Query Enhancement Agent**\n\n**Original:** "${acronymProcessing.original_query}"\n\n**Enhanced:** "${acronymProcessing.enhanced_query}"${acronymsList ? `\n\n**Acronyms expanded:** ${acronymsList}` : ''}`,
                  timestamp: new Date().toISOString(),
                  agentType: 'query_enhancer',
                  agentData: {
                    original_query: acronymProcessing.original_query,
                    enhanced_query: acronymProcessing.enhanced_query,
                    acronyms_found: acronymProcessing.acronyms_in_query?.map(a => ({
                      acronym: a.acronym,
                      expansion: a.expansion || a.fullword || ''
                    }))
                  }
                });
              }
              
              // Add the main assistant message
              newMessages.push({ 
                id: assistantMsgId, 
                role: 'assistant' as const, 
                content: displayContent || 'No response received', 
                isLoading: false,
                timestamp: new Date().toISOString()
              });
              
              // Insert Response Normalizer Agent message AFTER assistant response (if acronyms were applied)
              if (acronymProcessing?.acronyms_in_response && acronymProcessing.acronyms_in_response.length > 0) {
                const acronymsList = acronymProcessing.acronyms_in_response.map(a => 
                  `**${a.acronym}** = ${a.fullword || a.expansion || ''}${(a.mentions || 1) > 1 ? ` (×${a.mentions})` : ''}`
                ).join(', ');
                
                newMessages.push({
                  id: `${assistantMsgId}_agent_response`,
                  role: 'agent',
                  content: `**Response Normalizer Agent**\n\n**Domain terminology identified:** ${acronymsList}${acronymProcessing.glossary ? `\n\n**Glossary:** ${acronymProcessing.glossary}` : ''}`,
                  timestamp: new Date().toISOString(),
                  agentType: 'response_normalizer',
                  agentData: {
                    acronyms_applied: acronymProcessing.acronyms_in_response.map(a => ({
                      acronym: a.acronym,
                      fullword: a.fullword || a.expansion || '',
                      mentions: a.mentions || 1
                    })),
                    glossary: acronymProcessing.glossary
                  }
                });
              }
            } else {
              newMessages.push(m);
            }
          }
          
          newConvs.set(activeDoc.id, {
            ...conv,
            messages: newMessages
          });
        }
        return newConvs;
      });

    } catch (err: any) {
      setConversations(prev => {
        const newConvs = new Map(prev);
        const conv = newConvs.get(activeDoc.id);
        if (conv) {
          newConvs.set(activeDoc.id, {
            ...conv,
            messages: conv.messages.map(m =>
              m.id === assistantMsgId
                ? { 
                    ...m,
                    content: `Error: ${err.message || 'Failed to get response'}`,
                    isLoading: false
                  }
                : m
            )
          });
        }
        return newConvs;
      });
      setError(err.message || 'Failed to get response');
    } finally {
      setIsTyping(false);
    }
  }, [activeDoc, isTyping, messages]);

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
};

// ==================== useDocuments Hook ====================
interface UseDocumentsOptions {
  autoFetch?: boolean;
  filterCompleted?: boolean;
  pollInterval?: number; // ms to poll when documents are processing
}

export const useDocuments = (options: UseDocumentsOptions = {}) => {
  const { autoFetch = true, filterCompleted = false, pollInterval = 5000 } = options; // Reduced from 3s to 5s
  const [documents, setDocuments] = useState<Document[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const prevDocumentsRef = useRef<Document[]>([]);
  const processingNotificationRef = useRef<string | null>(null);
  
  // Use safe notification hook (returns null if not in provider)
  const notification = useNotificationSafe();

  // Detect document status changes (processing -> completed)
  useEffect(() => {
    if (!notification) return;
    
    const prevDocs = prevDocumentsRef.current;
    
    // Find documents that just completed processing
    documents.forEach((doc) => {
      const prevDoc = prevDocs.find((d) => d.id === doc.id);
      
      if (prevDoc && prevDoc.status === 'processing' && doc.status === 'completed') {
        // Document just finished processing!
        notification.success(
          'Document Ready',
          `"${doc.original_filename}" has been processed and is ready for analysis.`
        );
      }
      
      if (prevDoc && prevDoc.status === 'processing' && doc.status === 'failed') {
        notification.error(
          'Processing Failed',
          `"${doc.original_filename}" could not be processed.`
        );
      }
    });
    
    // Check if all processing docs are now complete
    const hadProcessing = prevDocs.some((d) => d.status === 'processing' || d.status === 'pending');
    const hasProcessing = documents.some((d) => d.status === 'processing' || d.status === 'pending');
    
    // If we had processing notifications and all processing is done, dismiss them
    if (hadProcessing && !hasProcessing && processingNotificationRef.current) {
      notification.removeToast(processingNotificationRef.current);
      processingNotificationRef.current = null;
    }
    
    // Update previous documents reference
    prevDocumentsRef.current = documents;
  }, [documents, notification]);

  const fetchDocuments = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await api.get('/documents?skip=0&limit=100');
      let docs = response.data?.documents ?? response.data ?? [];
      
      if (filterCompleted) {
        docs = docs.filter((d: Document) => d.status === 'completed');
      }
      
      setDocuments(docs);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to fetch documents');
    } finally {
      setLoading(false);
    }
  }, [filterCompleted]);

  const uploadDocument = useCallback(async (file: File) => {
    // Show processing notification
    if (notification) {
      if (processingNotificationRef.current) {
        notification.removeToast(processingNotificationRef.current);
      }
      processingNotificationRef.current = notification.processing(
        'Processing Document',
        `Uploading and analyzing "${file.name}"...`
      );
    }
    
    try {
    const formData = new FormData();
    formData.append('file', file);
    
    const response = await api.post('/documents/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    
    await fetchDocuments();
      
      // Don't dismiss processing notification here - it will be dismissed when doc completes
      notification?.info('Upload Complete', `"${file.name}" is now being processed.`);
      
    return response.data;
    } catch (err: any) {
      // Dismiss processing notification on error
      if (processingNotificationRef.current && notification) {
        notification.removeToast(processingNotificationRef.current);
        processingNotificationRef.current = null;
      }
      notification?.error('Upload Failed', err.response?.data?.detail || `Failed to upload "${file.name}"`);
      throw err;
    }
  }, [fetchDocuments, notification]);

  const deleteDocument = useCallback(async (id: number) => {
    const docToDelete = documents.find((d) => d.id === id);
    const filename = docToDelete?.original_filename || 'Document';
    
    try {
    await api.delete(`/documents/${id}`);
    await fetchDocuments();
      notification?.success('Document Deleted', `"${filename}" has been removed.`);
    } catch (err: any) {
      notification?.error('Delete Failed', err.response?.data?.detail || `Failed to delete "${filename}"`);
      throw err;
    }
  }, [fetchDocuments, notification, documents]);

  // Initial fetch
  useEffect(() => {
    if (autoFetch) {
      fetchDocuments();
    }
  }, [autoFetch, fetchDocuments]);

  // Auto-poll when there are processing/pending documents
  useEffect(() => {
    const hasProcessingDocs = documents.some(
      (doc) => doc.status === 'processing' || doc.status === 'pending'
    );

    // Clear existing poll
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }

    // Start polling if there are processing documents
    if (hasProcessingDocs) {
      pollRef.current = setInterval(() => {
        fetchDocuments();
      }, pollInterval);
    }

    return () => {
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };
  }, [documents, pollInterval, fetchDocuments]);

  return {
    documents,
    loading,
    error,
    refresh: fetchDocuments,
    upload: uploadDocument,
    remove: deleteDocument,
  };
};

// ==================== useStats Hook ====================
export const useStats = () => {
  const [stats, setStats] = useState<Stats | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchStats = useCallback(async () => {
    setLoading(true);
    try {
      const response = await api.get('/statistics');
      setStats(response.data);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to fetch statistics');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchStats();
    const interval = setInterval(fetchStats, 30000); // Reduced from 10s to 30s
    return () => clearInterval(interval);
  }, [fetchStats]);

  return { stats, loading, error, refresh: fetchStats };
};

// ==================== useHealthCheck Hook ====================
export const useHealthCheck = () => {
  const [isHealthy, setIsHealthy] = useState(true);
  const [loading, setLoading] = useState(true);

  const checkHealth = useCallback(async () => {
    try {
      await api.get('/health');
      setIsHealthy(true);
    } catch {
      setIsHealthy(false);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    checkHealth();
    const interval = setInterval(checkHealth, 60000); // Reduced from 30s to 60s
    return () => clearInterval(interval);
  }, [checkHealth]);

  return { isHealthy, loading, checkHealth };
};

// ==================== useCases Hook ====================

export const useCases = () => {
  const [cases, setCases] = useState<Case[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchCases = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await api.get('/cases');
      setCases(response.data?.cases ?? []);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to fetch cases');
    } finally {
      setLoading(false);
    }
  }, []);

  const createCase = useCallback(async (name: string, description?: string, caseNumber?: string) => {
    const response = await api.post('/cases', {
      name,
      description,
      case_number: caseNumber
    });
    await fetchCases();
    return response.data;
  }, [fetchCases]);

  const deleteCase = useCallback(async (caseId: number) => {
    await api.delete(`/cases/${caseId}`);
    await fetchCases();
  }, [fetchCases]);

  const uploadToCase = useCallback(async (caseId: number, files: File[]) => {
    const formData = new FormData();
    files.forEach(file => formData.append('files', file));
    
    const response = await api.post(`/cases/${caseId}/documents`, formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    
    await fetchCases();
    return response.data;
  }, [fetchCases]);

  useEffect(() => {
    fetchCases();
  }, [fetchCases]);

  return {
    cases,
    loading,
    error,
    refresh: fetchCases,
    createCase,
    deleteCase,
    uploadToCase,
  };
};

// ==================== useCaseChat Hook ====================
export const useCaseChat = () => {
  const [conversations, setConversations] = useState<Map<number, CaseConversation>>(new Map());
  const [activeCaseId, setActiveCaseId] = useState<number | null>(null);
  const [isTyping, setIsTyping] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const generateMessageId = () => `msg_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;

  const activeConversation = activeCaseId ? conversations.get(activeCaseId) : null;
  const activeCase = activeConversation?.case || null;
  const messages = activeConversation?.messages || [];

  const selectCase = useCallback((caseData: Case | null) => {
    // Handle null to go back to selection
    if (!caseData) {
      setActiveCaseId(null);
      return;
    }
    
    if (conversations.has(caseData.id)) {
      setActiveCaseId(caseData.id);
      return;
    }

    const welcomeMessage: DisplayMessage = {
      id: generateMessageId(),
      role: 'assistant',
      content: `Hello! I'm ready to help you with the case **"${caseData.name}"** containing ${caseData.document_count} document(s).\n\nYou can:\n- Ask me to **analyze** all documents in the case\n- Ask **questions** that span multiple documents\n- Get a **comprehensive overview** of the case\n\nWhat would you like to know?`
    };

    const newConversation: CaseConversation = {
      case: caseData,
      messages: [welcomeMessage]
    };

    setConversations(prev => new Map(prev).set(caseData.id, newConversation));
    setActiveCaseId(caseData.id);
  }, [conversations]);

  const sendMessage = useCallback(async (messageText: string) => {
    if (!messageText.trim() || !activeCase || isTyping) return;

    const userMessage: DisplayMessage = {
      id: generateMessageId(),
      role: 'user',
      content: messageText.trim(),
      timestamp: new Date().toISOString()
    };

    const assistantMsgId = generateMessageId();
    
    setConversations(prev => {
      const newConvs = new Map(prev);
      const conv = newConvs.get(activeCase.id);
      if (conv) {
        newConvs.set(activeCase.id, {
          ...conv,
          messages: [...conv.messages, userMessage, {
            id: assistantMsgId,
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
      // Filter out agent messages and loading messages for history
      const history = messages
        .filter(m => !m.isLoading && m.role !== 'agent')
        .map(m => ({ role: m.role as 'user' | 'assistant', content: m.content }));

      const token = localStorage.getItem('auth-token');
      const API_BASE_URL = import.meta.env.VITE_API_URL || '/api';
      
      // Use streaming endpoint for case chat
      const response = await fetch(`${API_BASE_URL}/cases/${activeCase.id}/chat/stream`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${token}`
        },
        body: JSON.stringify({
          message: messageText.trim(),
          conversation_history: history,
        })
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const reader = response.body?.getReader();
      const decoder = new TextDecoder();
      let accumulatedContent = '';

      if (reader) {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          
          const chunk = decoder.decode(value, { stream: true });
          const lines = chunk.split('\n');
          
          for (const line of lines) {
            if (line.startsWith('data: ')) {
              const data = line.slice(6).trim();
              
              if (data === '[DONE]') break;
              if (data.startsWith('[ERROR:')) throw new Error(data);
              
              try {
                const parsed = JSON.parse(data);
                accumulatedContent += parsed.text || '';
              } catch {
                accumulatedContent += data;
              }
              
              setConversations(prev => {
                const newConvs = new Map(prev);
                const conv = newConvs.get(activeCase.id);
                if (conv) {
                  newConvs.set(activeCase.id, {
                    ...conv,
                    messages: conv.messages.map(m =>
                      m.id === assistantMsgId
                        ? { ...m, content: accumulatedContent, isLoading: true }
                        : m
                    )
                  });
                }
                return newConvs;
              });
            }
          }
        }
      }

      // Mark message as complete
      setConversations(prev => {
        const newConvs = new Map(prev);
        const conv = newConvs.get(activeCase.id);
        if (conv) {
          newConvs.set(activeCase.id, {
            ...conv,
            messages: conv.messages.map(m =>
              m.id === assistantMsgId
                ? { 
                    id: m.id, 
                    role: 'assistant' as const, 
                    content: accumulatedContent || 'No response received', 
                    isLoading: false,
                    timestamp: new Date().toISOString()
                  }
                : m
            )
          });
        }
        return newConvs;
      });

    } catch (err: any) {
      setConversations(prev => {
        const newConvs = new Map(prev);
        const conv = newConvs.get(activeCase.id);
        if (conv) {
          newConvs.set(activeCase.id, {
            ...conv,
            messages: conv.messages.map(m =>
              m.id === assistantMsgId
                ? { ...m, content: `Error: ${err.message}`, isLoading: false }
                : m
            )
          });
        }
        return newConvs;
      });
      setError(err.message || 'Failed to get response');
    } finally {
      setIsTyping(false);
    }
  }, [activeCase, isTyping, messages]);

  return {
    conversations,
    activeCaseId,
    activeCase,
    messages,
    isTyping,
    error,
    selectCase,
    sendMessage,
    setActiveCaseId,
    clearError: () => setError(null),
  };
};

