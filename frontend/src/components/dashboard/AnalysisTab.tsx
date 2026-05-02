import React, { useState } from 'react';
import { 
  FileText, 
  RefreshCw, 
  Loader, 
  X, 
  ChevronLeft,
  MessageSquare
} from 'lucide-react';
import { useDocuments, useChat } from '../../hooks';
import { Document } from '../../types';
import { Button, Card, StatusBadge } from '../ui';
import { ChatInterface } from '../chat';

interface AnalysisTabProps {
  initialDocument?: Document | null;
}

export const AnalysisTab: React.FC<AnalysisTabProps> = ({ initialDocument }) => {
  const [showDocSelector, setShowDocSelector] = useState(!initialDocument);

  const { documents, loading: loadingDocs, refresh } = useDocuments({ filterCompleted: true });
  
  const {
    activeDoc,
    messages,
    openConversations,
    isTyping,
    messagesEndRef,
    selectDocument,
    closeConversation,
    sendMessage,
    setActiveDocId,
  } = useChat();

  // Select initial document if provided
  React.useEffect(() => {
    if (initialDocument && !activeDoc) {
      selectDocument(initialDocument);
      setShowDocSelector(false);
    }
  }, [initialDocument, activeDoc, selectDocument]);

  const formatDate = (dateString: string) => {
    return new Date(dateString).toLocaleDateString('en-US', {
      month: 'short',
      day: 'numeric',
      year: 'numeric'
    });
  };

  const handleSelectDocument = (doc: Document) => {
    selectDocument(doc);
    setShowDocSelector(false);
  };

  const handleCloseConversation = (docId: number, e: React.MouseEvent) => {
    e.stopPropagation();
    closeConversation(docId);
    if (openConversations.length <= 1) {
      setShowDocSelector(true);
    }
  };

  const handleSendMessage = async (messageText: string) => {
    await sendMessage(messageText);
  };

  // Document Selector View
  if (showDocSelector) {
    return (
      <div>
        <h3 className="text-2xl font-bold text-gray-900 mb-6">Document Analysis</h3>
        
        <div className="space-y-6">
          {/* Open Conversations */}
          {openConversations.length > 0 && (
            <Card className="bg-indigo-50 border border-indigo-100">
              <h4 className="text-sm font-semibold text-gray-600 uppercase mb-3 flex items-center gap-2">
                <MessageSquare className="w-4 h-4 text-indigo-500" />
                Open Conversations ({openConversations.length})
              </h4>
              <div className="flex flex-wrap gap-2">
                {openConversations.map((conv) => (
                  <button
                    key={conv.document.id}
                    onClick={() => {
                      setActiveDocId(conv.document.id);
                      setShowDocSelector(false);
                    }}
                    className="flex items-center gap-2 px-3 py-2 bg-white border border-indigo-200 rounded-lg hover:bg-indigo-100 transition-colors group"
                  >
                    <FileText className="w-4 h-4 text-indigo-600" />
                    <span className="text-sm text-gray-700 truncate max-w-[150px]">
                      {conv.document.original_filename}
                    </span>
                    <button
                      onClick={(e) => handleCloseConversation(conv.document.id, e)}
                      className="ml-1 p-0.5 hover:bg-red-100 rounded opacity-0 group-hover:opacity-100 transition-opacity"
                    >
                      <X className="w-3 h-3 text-gray-400 hover:text-red-500" />
                    </button>
                  </button>
                ))}
              </div>
            </Card>
          )}

          {/* Analysis Options */}
          <div>
            <h4 className="text-sm font-semibold text-gray-600 uppercase mb-3">Analysis Options</h4>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <button className="p-4 border border-gray-200 rounded-xl hover:border-indigo-500 hover:bg-indigo-50 transition-all text-left group">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 bg-indigo-100 rounded-lg flex items-center justify-center group-hover:bg-indigo-200 transition-colors">
                    <span className="text-xl">📋</span>
                  </div>
                  <div>
                    <h4 className="font-semibold text-gray-900">Briefing Note</h4>
                    <p className="text-sm text-gray-600">Generate comprehensive analysis</p>
                  </div>
                </div>
              </button>
              <button className="p-4 border border-gray-200 rounded-xl hover:border-indigo-500 hover:bg-indigo-50 transition-all text-left group">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 bg-purple-100 rounded-lg flex items-center justify-center group-hover:bg-purple-200 transition-colors">
                    <span className="text-xl">🔍</span>
                  </div>
                  <div>
                    <h4 className="font-semibold text-gray-900">Key Extraction</h4>
                    <p className="text-sm text-gray-600">Extract important information</p>
                  </div>
                </div>
              </button>
              <button className="p-4 border border-gray-200 rounded-xl hover:border-indigo-500 hover:bg-indigo-50 transition-all text-left group">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 bg-blue-100 rounded-lg flex items-center justify-center group-hover:bg-blue-200 transition-colors">
                    <span className="text-xl">💬</span>
                  </div>
                  <div>
                    <h4 className="font-semibold text-gray-900">Q&A Chat</h4>
                    <p className="text-sm text-gray-600">Ask questions about document</p>
                  </div>
                </div>
              </button>
              <button className="p-4 border border-gray-200 rounded-xl hover:border-indigo-500 hover:bg-indigo-50 transition-all text-left group">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 bg-green-100 rounded-lg flex items-center justify-center group-hover:bg-green-200 transition-colors">
                    <span className="text-xl">📊</span>
                  </div>
                  <div>
                    <h4 className="font-semibold text-gray-900">Comparison</h4>
                    <p className="text-sm text-gray-600">Compare multiple documents</p>
                  </div>
                </div>
              </button>
            </div>
          </div>

          {/* Document Selection */}
          <Card>
            <div className="flex items-center justify-between mb-4">
              <h4 className="font-semibold text-gray-900 flex items-center gap-2">
                <FileText className="w-5 h-5 text-indigo-500" />
                Select a Document to Chat
              </h4>
              <button
                onClick={refresh}
                disabled={loadingDocs}
                className="p-2 rounded-lg hover:bg-gray-100 transition-colors"
              >
                <RefreshCw className={`w-4 h-4 text-gray-500 ${loadingDocs ? 'animate-spin' : ''}`} />
              </button>
            </div>
            
            {loadingDocs ? (
              <div className="flex justify-center py-8">
                <Loader className="w-8 h-8 text-indigo-600 animate-spin" />
              </div>
            ) : documents.length === 0 ? (
              <div className="text-center py-8">
                <div className="w-16 h-16 bg-gray-100 rounded-full flex items-center justify-center mx-auto mb-4">
                  <FileText className="w-8 h-8 text-gray-400" />
                </div>
                <p className="text-gray-500 font-medium">No completed documents available</p>
                <p className="text-gray-400 text-sm mt-1">Upload and process documents first</p>
              </div>
            ) : (
              <div className="space-y-3 max-h-[400px] overflow-y-auto pr-2">
                {documents.map((doc) => (
                  <div
                    key={doc.id}
                    onClick={() => handleSelectDocument(doc)}
                    className="p-4 border border-gray-200 rounded-xl hover:border-indigo-500 hover:shadow-md transition-all cursor-pointer group"
                  >
                    <div className="flex justify-between items-start">
                      <div className="flex items-start gap-3">
                        <div className="w-10 h-10 bg-indigo-50 rounded-lg flex items-center justify-center group-hover:bg-indigo-100 transition-colors">
                          <FileText className="w-5 h-5 text-indigo-600" />
                        </div>
                        <div>
                          <h5 className="font-semibold text-gray-900 group-hover:text-indigo-600 transition-colors">
                            {doc.original_filename}
                          </h5>
                          <p className="text-sm text-gray-500 mt-0.5">
                            Processed {formatDate(doc.processed_at || doc.uploaded_at)}
                          </p>
                          <p className="text-xs text-gray-400 mt-1">
                            {doc.page_count ? `${doc.page_count} pages` : 'Pages: N/A'} • {doc.language_detected || 'Language: N/A'}
                          </p>
                        </div>
                      </div>
                      <StatusBadge status={doc.status} />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Card>
        </div>
      </div>
    );
  }

  // Chat View
  if (!activeDoc) {
    return (
      <div className="text-center py-12">
        <p className="text-gray-500">No document selected</p>
        <Button onClick={() => setShowDocSelector(true)} className="mt-4">
          Select a Document
        </Button>
      </div>
    );
  }

  return (
    <div>
      {/* Back Button and Document Info */}
      <div className="flex items-center justify-between mb-4">
        <button
          onClick={() => setShowDocSelector(true)}
          className="flex items-center gap-2 text-gray-600 hover:text-indigo-600 transition-colors"
        >
          <ChevronLeft className="w-5 h-5" />
          <span className="font-medium">Back to Documents</span>
        </button>
        
        {openConversations.length > 1 && (
          <div className="flex items-center gap-2">
            <span className="text-sm text-gray-500">{openConversations.length} active chats</span>
            <div className="flex -space-x-2">
              {openConversations.slice(0, 3).map((conv) => (
                <button
                  key={conv.document.id}
                  onClick={() => setActiveDocId(conv.document.id)}
                  className={`w-8 h-8 rounded-full flex items-center justify-center text-xs font-medium border-2 border-white ${
                    conv.document.id === activeDoc.id
                      ? 'bg-indigo-500 text-white'
                      : 'bg-gray-200 text-gray-600 hover:bg-gray-300'
                  }`}
                  title={conv.document.original_filename}
                >
                  {conv.document.original_filename.charAt(0).toUpperCase()}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Enhanced Chat Interface */}
      <ChatInterface
        document={activeDoc}
        messages={messages}
        isTyping={isTyping}
        onSendMessage={handleSendMessage}
        messagesEndRef={messagesEndRef}
      />
    </div>
  );
};
