// frontend/src/pages/DashboardPage.tsx
import React, { useState, useRef } from 'react';
import { 
  FileText, 
  Upload, 
  Clock, 
  Settings, 
  BarChart3, 
  MessageSquare,
  RefreshCw,
  Trash2,
  ChevronLeft,
  LogOut,
  CheckCircle,
  AlertCircle,
  FolderOpen,
  Plus,
  X,
  FolderPlus
} from 'lucide-react';
import { useAuth } from '../auth';
import { useDocuments, useStats, useChat, useHealthCheck, useCases, useCaseChat } from '../api/hooks';
import { ChatBox } from '../components/ChatBox';
import { Document, DashboardTab, Case } from '../types';

export const DashboardPage: React.FC = () => {
  const [activeTab, setActiveTab] = useState<DashboardTab>('upload');
  const { user, logout } = useAuth();
  const { isHealthy } = useHealthCheck();
  
  const { stats } = useStats();
  const { documents, loading: docsLoading, refresh: refreshDocs, upload, remove } = useDocuments();
  const { 
    messages, 
    isTyping, 
    selectDocument, 
    sendMessage,
    activeDoc 
  } = useChat();

  // Case management
  const { 
    cases, 
    loading: casesLoading, 
    refresh: refreshCases, 
    createCase, 
    deleteCase, 
    uploadToCase 
  } = useCases();
  
  const {
    messages: caseMessages,
    isTyping: caseIsTyping,
    selectCase,
    sendMessage: sendCaseMessage,
    activeCase
  } = useCaseChat();

  // Case creation modal state
  const [showCreateCase, setShowCreateCase] = useState(false);
  const [newCaseName, setNewCaseName] = useState('');
  const [newCaseDescription, setNewCaseDescription] = useState('');
  const [newCaseNumber, setNewCaseNumber] = useState('');
  const [selectedCaseForUpload, setSelectedCaseForUpload] = useState<Case | null>(null);
  const [uploadingToCase, setUploadingToCase] = useState(false);
  const caseFileInputRef = useRef<HTMLInputElement>(null);

  const tabs = [
    { id: 'upload' as const, label: 'Upload', icon: Upload },
    { id: 'cases' as const, label: 'Cases', icon: FolderOpen },
    { id: 'analysis' as const, label: 'Analysis', icon: MessageSquare },
    { id: 'history' as const, label: 'History', icon: Clock },
    { id: 'settings' as const, label: 'Settings', icon: Settings },
  ];

  const handleFileUpload = async (files: FileList | null) => {
    if (!files) return;
    for (const file of Array.from(files)) {
      try {
        await upload(file);
      } catch (error) {
        console.error('Upload failed:', error);
      }
    }
  };

  const handleAnalyzeDocument = (doc: Document) => {
    selectDocument(doc);
    setActiveTab('analysis');
  };

  const handleCreateCase = async () => {
    if (!newCaseName.trim()) return;
    try {
      await createCase(newCaseName.trim(), newCaseDescription.trim() || undefined, newCaseNumber.trim() || undefined);
      setShowCreateCase(false);
      setNewCaseName('');
      setNewCaseDescription('');
      setNewCaseNumber('');
    } catch (error) {
      console.error('Failed to create case:', error);
    }
  };

  const handleUploadToCase = async (files: FileList | null) => {
    if (!files || !selectedCaseForUpload) return;
    setUploadingToCase(true);
    try {
      await uploadToCase(selectedCaseForUpload.id, Array.from(files));
      setSelectedCaseForUpload(null);
    } catch (error) {
      console.error('Upload to case failed:', error);
    } finally {
      setUploadingToCase(false);
    }
  };

  const handleAnalyzeCase = (caseData: Case) => {
    selectCase(caseData);
    setActiveTab('analysis');
  };

  const formatDate = (dateString: string) => {
    return new Date(dateString).toLocaleDateString('en-US', {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit'
    });
  };

  const getStatusBadge = (status: string) => {
    const badges: Record<string, { bg: string; text: string; icon: React.ReactNode }> = {
      pending: { bg: 'bg-yellow-100', text: 'text-yellow-700', icon: <Clock className="w-3 h-3" /> },
      processing: { bg: 'bg-blue-100', text: 'text-blue-700', icon: <RefreshCw className="w-3 h-3 animate-spin" /> },
      completed: { bg: 'bg-green-100', text: 'text-green-700', icon: <CheckCircle className="w-3 h-3" /> },
      failed: { bg: 'bg-red-100', text: 'text-red-700', icon: <AlertCircle className="w-3 h-3" /> },
    };
    const badge = badges[status] || badges.pending;
    return (
      <span className={`inline-flex items-center gap-1 px-2 py-1 rounded-full text-xs font-medium ${badge.bg} ${badge.text}`}>
        {badge.icon}
        {status.charAt(0).toUpperCase() + status.slice(1)}
      </span>
    );
  };

  // Stat Card Component (inline for better control)
  const StatCard = ({ title, value, icon, color }: { title: string; value: number; icon: React.ReactNode; color: string }) => {
    const colors: Record<string, string> = {
      indigo: 'bg-emerald-600',
      green: 'bg-green-600',
      yellow: 'bg-amber-500',
      purple: 'bg-teal-600',
    };
    return (
      <div className="bg-white rounded-xl p-5 shadow-sm border border-gray-100 hover:shadow-md transition-shadow">
        <div className="flex items-center gap-4">
          <div className={`w-12 h-12 ${colors[color]} rounded-xl flex items-center justify-center text-white shadow-lg`}>
            {icon}
          </div>
          <div>
            <p className="text-sm text-gray-500 font-medium">{title}</p>
            <p className="text-2xl font-bold text-gray-900">{value}</p>
          </div>
        </div>
      </div>
    );
  };

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white border-b border-gray-200 sticky top-0 z-40">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex items-center justify-between h-16">
            {/* Logo */}
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 bg-gradient-to-br from-emerald-600 to-teal-700 rounded-xl flex items-center justify-center shadow-lg">
                <svg className="w-5 h-5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
                </svg>
              </div>
              <div>
                <h1 className="text-base font-bold text-gray-900">On-Prem Document Intelligence</h1>
                <p className="text-xs text-gray-500">Self-hosted RAG for documents</p>
              </div>
            </div>

            {/* Right Side */}
            <div className="flex items-center gap-4">
              {/* Status */}
              <div className="hidden sm:flex items-center gap-2 px-3 py-1.5 bg-gray-50 rounded-full">
                <div className={`w-2 h-2 rounded-full ${isHealthy ? 'bg-green-500' : 'bg-red-500'}`} />
                <span className="text-xs text-gray-600">{isHealthy ? 'Online' : 'Offline'}</span>
              </div>

              {/* User */}
              <div className="flex items-center gap-2">
                <div className="w-8 h-8 bg-gradient-to-br from-emerald-500 to-green-600 rounded-full flex items-center justify-center text-white text-sm font-medium shadow">
                  {user?.username?.[0]?.toUpperCase() || 'U'}
                </div>
                <span className="hidden sm:block text-sm font-medium text-gray-700">{user?.username}</span>
              </div>

              {/* Logout */}
              <button
                onClick={logout}
                className="flex items-center gap-1.5 px-3 py-1.5 text-sm text-gray-600 hover:text-red-600 hover:bg-red-50 rounded-lg transition-colors"
              >
                <LogOut className="w-4 h-4" />
                <span className="hidden sm:inline">Logout</span>
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
        {/* Stats Grid - FIXED: Using explicit grid with gap */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-6">
          <StatCard
            title="Total Documents"
            value={stats?.total_documents ?? 0}
            icon={<FileText className="w-5 h-5" />}
            color="indigo"
          />
          <StatCard
            title="Completed"
            value={stats?.completed ?? 0}
            icon={<BarChart3 className="w-5 h-5" />}
            color="green"
          />
          <StatCard
            title="Processing"
            value={stats?.processing ?? 0}
            icon={<Clock className="w-5 h-5" />}
            color="yellow"
          />
          <StatCard
            title="Pages Processed"
            value={stats?.total_pages_processed ?? 0}
            icon={<FileText className="w-5 h-5" />}
            color="purple"
          />
        </div>

        {/* Tab Container */}
        <div className="bg-white rounded-xl shadow-sm border border-gray-200 overflow-hidden">
          {/* Tab Navigation */}
          <div className="border-b border-gray-200 bg-gray-50">
            <nav className="flex">
              {tabs.map((tab) => (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center gap-2 px-5 py-3 text-sm font-medium border-b-2 transition-colors ${
                    activeTab === tab.id
                      ? 'border-emerald-600 text-emerald-700 bg-white'
                      : 'border-transparent text-gray-500 hover:text-gray-700 hover:bg-gray-100'
                  }`}
                >
                  <tab.icon className="w-4 h-4" />
                  {tab.label}
                </button>
              ))}
            </nav>
          </div>

          {/* Tab Content */}
          <div className="p-6">
            {/* Upload Tab */}
            {activeTab === 'upload' && (
              <div>
                <h3 className="text-lg font-bold text-gray-900 mb-4">Upload Documents</h3>
                <div
                  className="border-2 border-dashed border-gray-300 rounded-xl p-10 text-center hover:border-emerald-500 hover:bg-emerald-50/50 transition-colors cursor-pointer"
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => {
                    e.preventDefault();
                    handleFileUpload(e.dataTransfer.files);
                  }}
                  onClick={() => document.getElementById('file-input')?.click()}
                >
                  <input
                    id="file-input"
                    type="file"
                    multiple
                    accept=".pdf,.jpg,.jpeg,.png,.tiff"
                    onChange={(e) => handleFileUpload(e.target.files)}
                    className="hidden"
                  />
                  <div className="w-14 h-14 bg-emerald-100 rounded-full flex items-center justify-center mx-auto mb-4">
                    <Upload className="w-6 h-6 text-emerald-600" />
                  </div>
                  <h4 className="text-base font-semibold text-gray-900 mb-1">
                    Drop files here or click to upload
                  </h4>
                  <p className="text-sm text-gray-500 mb-4">
                    Supports PDF, JPG, PNG, TIFF (max 50MB)
                  </p>
                  <button className="px-5 py-2 bg-emerald-600 text-white text-sm font-medium rounded-lg hover:bg-emerald-700 transition-colors">
                    Select Files
                  </button>
                </div>

                {/* Recent Uploads */}
                {documents.length > 0 && (
                  <div className="mt-6">
                    <h4 className="text-base font-semibold text-gray-900 mb-3">Recent Documents</h4>
                    <div className="space-y-2">
                      {documents.slice(0, 5).map((doc) => (
                        <div
                          key={doc.id}
                          className="flex items-center justify-between p-3 bg-gray-50 rounded-lg hover:bg-gray-100 transition-colors"
                        >
                          <div className="flex items-center gap-3 min-w-0">
                            <FileText className="w-5 h-5 text-emerald-600 flex-shrink-0" />
                            <div className="min-w-0">
                              <p className="font-medium text-gray-900 text-sm truncate">{doc.original_filename}</p>
                              <p className="text-xs text-gray-500">{formatDate(doc.uploaded_at)}</p>
                            </div>
                          </div>
                          <div className="flex items-center gap-2 flex-shrink-0">
                            {getStatusBadge(doc.status)}
                            {doc.status === 'completed' && (
                              <button
                                onClick={() => handleAnalyzeDocument(doc)}
                                className="px-3 py-1 text-xs font-medium bg-emerald-100 text-emerald-700 rounded-lg hover:bg-emerald-200 transition-colors"
                              >
                                Analyze
                              </button>
                            )}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Analysis Tab */}
            {activeTab === 'analysis' && (
              <div>
                {/* Case Chat */}
                {activeCase ? (
                  <div>
                    <button
                      onClick={() => selectCase(null)}
                      className="mb-4 text-sm text-emerald-600 hover:text-emerald-800 flex items-center gap-1 font-medium"
                    >
                      <ChevronLeft className="w-4 h-4" />
                      Back to selection
                    </button>
                    <div className="mb-3 p-3 bg-teal-50 border border-teal-200 rounded-lg">
                      <div className="flex items-center gap-2">
                        <FolderOpen className="w-5 h-5 text-teal-600" />
                        <span className="font-semibold text-teal-900">{activeCase.name}</span>
                        <span className="text-xs text-teal-600 bg-teal-100 px-2 py-0.5 rounded-full">
                          {activeCase.document_count} documents
                        </span>
                      </div>
                    </div>
                    <ChatBox
                      messages={caseMessages}
                      isTyping={caseIsTyping}
                      onSendMessage={sendCaseMessage}
                      documentName={`Case: ${activeCase.name}`}
                    />
                  </div>
                ) : activeDoc ? (
                  /* Single Document Chat */
                  <div>
                    <button
                      onClick={() => selectDocument(null)}
                      className="mb-4 text-sm text-emerald-600 hover:text-emerald-800 flex items-center gap-1 font-medium"
                    >
                      <ChevronLeft className="w-4 h-4" />
                      Back to selection
                    </button>
                    <ChatBox
                      messages={messages}
                      isTyping={isTyping}
                      onSendMessage={sendMessage}
                      documentName={activeDoc.original_filename}
                    />
                  </div>
                ) : (
                  /* Selection Screen */
                  <div>
                    <h3 className="text-lg font-bold text-gray-900 mb-4">AI Analysis</h3>
                    
                    {/* Cases Section */}
                    {cases.filter(c => c.completed_count > 0).length > 0 && (
                      <div className="mb-6">
                        <p className="text-sm font-medium text-gray-700 mb-3 flex items-center gap-2">
                          <FolderOpen className="w-4 h-4 text-teal-600" />
                          Analyze a Case (Multi-document)
                        </p>
                        <div className="grid gap-3">
                          {cases.filter(c => c.completed_count > 0).map((caseItem) => (
                            <button
                              key={caseItem.id}
                              onClick={() => handleAnalyzeCase(caseItem)}
                              className="flex items-center gap-4 p-4 border border-teal-200 rounded-xl hover:border-purple-400 hover:bg-teal-50/50 transition-all text-left"
                            >
                              <div className="w-11 h-11 bg-teal-100 rounded-lg flex items-center justify-center flex-shrink-0">
                                <FolderOpen className="w-5 h-5 text-teal-600" />
                              </div>
                              <div className="min-w-0 flex-1">
                                <h4 className="font-semibold text-gray-900 text-sm truncate">{caseItem.name}</h4>
                                <p className="text-xs text-gray-500">
                                  {caseItem.completed_count} processed documents • Created {formatDate(caseItem.created_at)}
                                </p>
                              </div>
                              <span className="text-xs bg-teal-100 text-teal-700 px-2 py-1 rounded-full">
                                Multi-doc
                              </span>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Documents Section */}
                    <div>
                      <p className="text-sm font-medium text-gray-700 mb-3 flex items-center gap-2">
                        <FileText className="w-4 h-4 text-emerald-600" />
                        Analyze a Single Document
                      </p>
                      <div className="grid gap-3">
                        {documents.filter(d => d.status === 'completed').map((doc) => (
                          <button
                            key={doc.id}
                            onClick={() => handleAnalyzeDocument(doc)}
                            className="flex items-center gap-4 p-4 border border-gray-200 rounded-xl hover:border-emerald-500 hover:bg-emerald-50/50 transition-all text-left"
                          >
                            <div className="w-11 h-11 bg-emerald-100 rounded-lg flex items-center justify-center flex-shrink-0">
                              <FileText className="w-5 h-5 text-emerald-600" />
                            </div>
                            <div className="min-w-0">
                              <h4 className="font-semibold text-gray-900 text-sm truncate">{doc.original_filename}</h4>
                              <p className="text-xs text-gray-500">
                                {doc.page_count || 0} pages • {formatDate(doc.processed_at || doc.uploaded_at)}
                              </p>
                            </div>
                          </button>
                        ))}
                        {documents.filter(d => d.status === 'completed').length === 0 && (
                          <div className="text-center py-10 bg-gray-50 rounded-xl">
                            <FileText className="w-12 h-12 text-gray-300 mx-auto mb-3" />
                            <p className="text-gray-500 text-sm">No completed documents available</p>
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* History Tab */}
            {activeTab === 'history' && (
              <div>
                <div className="flex items-center justify-between mb-4">
                  <h3 className="text-lg font-bold text-gray-900">Document History</h3>
                  <button
                    onClick={refreshDocs}
                    disabled={docsLoading}
                    className="flex items-center gap-1.5 px-3 py-1.5 text-sm bg-gray-100 text-gray-700 rounded-lg hover:bg-gray-200 transition-colors disabled:opacity-50"
                  >
                    <RefreshCw className={`w-4 h-4 ${docsLoading ? 'animate-spin' : ''}`} />
                    Refresh
                  </button>
                </div>

                {docsLoading ? (
                  <div className="flex justify-center py-10">
                    <RefreshCw className="w-6 h-6 text-emerald-600 animate-spin" />
                  </div>
                ) : documents.length === 0 ? (
                  <div className="text-center py-10">
                    <FileText className="w-12 h-12 text-gray-300 mx-auto mb-3" />
                    <p className="text-gray-500 text-sm">No documents uploaded yet</p>
                  </div>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full">
                      <thead>
                        <tr className="bg-gray-50 border-b border-gray-200">
                          <th className="px-4 py-3 text-left text-xs font-semibold text-gray-600 uppercase tracking-wider">Document</th>
                          <th className="px-4 py-3 text-left text-xs font-semibold text-gray-600 uppercase tracking-wider">Case</th>
                          <th className="px-4 py-3 text-left text-xs font-semibold text-gray-600 uppercase tracking-wider">Status</th>
                          <th className="px-4 py-3 text-left text-xs font-semibold text-gray-600 uppercase tracking-wider">Pages</th>
                          <th className="px-4 py-3 text-left text-xs font-semibold text-gray-600 uppercase tracking-wider">Uploaded</th>
                          <th className="px-4 py-3 text-left text-xs font-semibold text-gray-600 uppercase tracking-wider">Actions</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-100">
                        {documents.map((doc) => (
                          <tr key={doc.id} className="hover:bg-gray-50 transition-colors">
                            <td className="px-4 py-3">
                              <div className="flex items-center gap-2">
                                <FileText className="w-4 h-4 text-emerald-600 flex-shrink-0" />
                                <span className="font-medium text-gray-900 text-sm truncate max-w-[200px]">{doc.original_filename}</span>
                              </div>
                            </td>
                            <td className="px-4 py-3">
                              {doc.case_name ? (
                                <span className="inline-flex items-center gap-1 px-2 py-0.5 bg-teal-100 text-teal-700 text-xs font-medium rounded-full">
                                  <FolderOpen className="w-3 h-3" />
                                  {doc.case_name}
                                </span>
                              ) : (
                                <span className="text-gray-400 text-sm">--</span>
                              )}
                            </td>
                            <td className="px-4 py-3">{getStatusBadge(doc.status)}</td>
                            <td className="px-4 py-3 text-sm text-gray-600">{doc.page_count || '-'}</td>
                            <td className="px-4 py-3 text-sm text-gray-500">{formatDate(doc.uploaded_at)}</td>
                            <td className="px-4 py-3">
                              <div className="flex items-center gap-2">
                                {doc.status === 'completed' && (
                                  <button
                                    onClick={() => handleAnalyzeDocument(doc)}
                                    className="text-emerald-600 hover:text-emerald-800 text-xs font-medium"
                                  >
                                    Analyze
                                  </button>
                                )}
                                <button
                                  onClick={() => remove(doc.id)}
                                  className="text-red-500 hover:text-red-700 p-1"
                                >
                                  <Trash2 className="w-4 h-4" />
                                </button>
                              </div>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}

            {/* Cases Tab */}
            {activeTab === 'cases' && (
              <div>
                <div className="flex items-center justify-between mb-4">
                  <h3 className="text-lg font-bold text-gray-900">Case Folders</h3>
                  <div className="flex gap-2">
                    <button
                      onClick={refreshCases}
                      disabled={casesLoading}
                      className="flex items-center gap-1.5 px-3 py-1.5 text-sm bg-gray-100 text-gray-700 rounded-lg hover:bg-gray-200 transition-colors disabled:opacity-50"
                    >
                      <RefreshCw className={`w-4 h-4 ${casesLoading ? 'animate-spin' : ''}`} />
                      Refresh
                    </button>
                    <button
                      onClick={() => setShowCreateCase(true)}
                      className="flex items-center gap-1.5 px-3 py-1.5 text-sm bg-emerald-600 text-white rounded-lg hover:bg-emerald-700 transition-colors"
                    >
                      <Plus className="w-4 h-4" />
                      New Case
                    </button>
                  </div>
                </div>

                {/* Create Case Modal */}
                {showCreateCase && (
                  <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50">
                    <div className="bg-white rounded-xl p-6 w-full max-w-md mx-4 shadow-xl">
                      <div className="flex items-center justify-between mb-4">
                        <h4 className="text-lg font-semibold text-gray-900">Create New Case</h4>
                        <button onClick={() => setShowCreateCase(false)} className="text-gray-400 hover:text-gray-600">
                          <X className="w-5 h-5" />
                        </button>
                      </div>
                      <div className="space-y-4">
                        <div>
                          <label className="block text-sm font-medium text-gray-700 mb-1">Case Name *</label>
                          <input
                            type="text"
                            value={newCaseName}
                            onChange={(e) => setNewCaseName(e.target.value)}
                            placeholder="e.g., Q4 Vendor Contracts"
                            className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-emerald-500 focus:border-transparent"
                          />
                        </div>
                        <div>
                          <label className="block text-sm font-medium text-gray-700 mb-1">Case Number (Optional)</label>
                          <input
                            type="text"
                            value={newCaseNumber}
                            onChange={(e) => setNewCaseNumber(e.target.value)}
                            placeholder="e.g., CASE-2024-001"
                            className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-emerald-500 focus:border-transparent"
                          />
                        </div>
                        <div>
                          <label className="block text-sm font-medium text-gray-700 mb-1">Description (Optional)</label>
                          <textarea
                            value={newCaseDescription}
                            onChange={(e) => setNewCaseDescription(e.target.value)}
                            placeholder="Brief description of the case..."
                            rows={3}
                            className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-emerald-500 focus:border-transparent"
                          />
                        </div>
                        <div className="flex gap-3 pt-2">
                          <button
                            onClick={() => setShowCreateCase(false)}
                            className="flex-1 px-4 py-2 text-sm font-medium text-gray-700 bg-gray-100 rounded-lg hover:bg-gray-200"
                          >
                            Cancel
                          </button>
                          <button
                            onClick={handleCreateCase}
                            disabled={!newCaseName.trim()}
                            className="flex-1 px-4 py-2 text-sm font-medium text-white bg-emerald-600 rounded-lg hover:bg-emerald-700 disabled:opacity-50 disabled:cursor-not-allowed"
                          >
                            Create Case
                          </button>
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                {/* Upload to Case Modal */}
                {selectedCaseForUpload && (
                  <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50">
                    <div className="bg-white rounded-xl p-6 w-full max-w-md mx-4 shadow-xl">
                      <div className="flex items-center justify-between mb-4">
                        <h4 className="text-lg font-semibold text-gray-900">Upload to "{selectedCaseForUpload.name}"</h4>
                        <button onClick={() => setSelectedCaseForUpload(null)} className="text-gray-400 hover:text-gray-600">
                          <X className="w-5 h-5" />
                        </button>
                      </div>
                      <div
                        className="border-2 border-dashed border-gray-300 rounded-xl p-8 text-center hover:border-emerald-500 hover:bg-emerald-50/50 transition-colors cursor-pointer"
                        onClick={() => caseFileInputRef.current?.click()}
                      >
                        <input
                          ref={caseFileInputRef}
                          type="file"
                          multiple
                          accept=".pdf,.jpg,.jpeg,.png,.tiff"
                          onChange={(e) => handleUploadToCase(e.target.files)}
                          className="hidden"
                        />
                        {uploadingToCase ? (
                          <div className="flex flex-col items-center">
                            <RefreshCw className="w-10 h-10 text-emerald-600 animate-spin mb-3" />
                            <p className="text-sm text-gray-600">Uploading documents...</p>
                          </div>
                        ) : (
                          <>
                            <FolderPlus className="w-12 h-12 text-gray-400 mx-auto mb-3" />
                            <p className="text-sm font-medium text-gray-700 mb-1">Click to select files</p>
                            <p className="text-xs text-gray-500">PDF, JPG, PNG (multiple files allowed)</p>
                          </>
                        )}
                      </div>
                    </div>
                  </div>
                )}

                {/* Cases List */}
                {casesLoading ? (
                  <div className="flex justify-center py-10">
                    <RefreshCw className="w-6 h-6 text-emerald-600 animate-spin" />
                  </div>
                ) : cases.length === 0 ? (
                  <div className="text-center py-10 bg-gray-50 rounded-xl">
                    <FolderOpen className="w-12 h-12 text-gray-300 mx-auto mb-3" />
                    <p className="text-gray-500 text-sm mb-4">No cases created yet</p>
                    <button
                      onClick={() => setShowCreateCase(true)}
                      className="px-4 py-2 text-sm font-medium bg-emerald-600 text-white rounded-lg hover:bg-emerald-700"
                    >
                      Create Your First Case
                    </button>
                  </div>
                ) : (
                  <div className="grid gap-4">
                    {cases.map((caseItem) => (
                      <div
                        key={caseItem.id}
                        className="bg-white border border-gray-200 rounded-xl p-4 hover:shadow-md transition-shadow"
                      >
                        <div className="flex items-start justify-between">
                          <div className="flex-1 min-w-0">
                            <div className="flex items-center gap-2">
                              <FolderOpen className="w-5 h-5 text-emerald-600 flex-shrink-0" />
                              <h4 className="font-semibold text-gray-900 truncate">{caseItem.name}</h4>
                            </div>
                            {caseItem.case_number && (
                              <p className="text-xs text-gray-500 mt-1">Case #: {caseItem.case_number}</p>
                            )}
                            {caseItem.description && (
                              <p className="text-sm text-gray-600 mt-1 line-clamp-2">{caseItem.description}</p>
                            )}
                            <div className="flex items-center gap-4 mt-2 text-xs text-gray-500">
                              <span>{caseItem.document_count} document(s)</span>
                              <span>{caseItem.completed_count} processed</span>
                              <span>Created: {formatDate(caseItem.created_at)}</span>
                            </div>
                          </div>
                          <div className="flex items-center gap-2 ml-4">
                            <button
                              onClick={() => setSelectedCaseForUpload(caseItem)}
                              className="p-2 text-gray-500 hover:text-emerald-600 hover:bg-indigo-50 rounded-lg transition-colors"
                              title="Upload documents"
                            >
                              <Upload className="w-4 h-4" />
                            </button>
                            {caseItem.completed_count > 0 && (
                              <button
                                onClick={() => handleAnalyzeCase(caseItem)}
                                className="px-3 py-1.5 text-xs font-medium bg-emerald-100 text-emerald-700 rounded-lg hover:bg-emerald-200 transition-colors"
                              >
                                Chat
                              </button>
                            )}
                            <button
                              onClick={() => deleteCase(caseItem.id)}
                              className="p-2 text-gray-500 hover:text-red-600 hover:bg-red-50 rounded-lg transition-colors"
                              title="Delete case"
                            >
                              <Trash2 className="w-4 h-4" />
                            </button>
                          </div>
                        </div>

                        {/* Documents in case */}
                        {caseItem.documents.length > 0 && (
                          <div className="mt-3 pt-3 border-t border-gray-100">
                            <p className="text-xs font-medium text-gray-500 mb-2">Documents:</p>
                            <div className="flex flex-wrap gap-2">
                              {caseItem.documents.slice(0, 5).map((doc) => (
                                <span
                                  key={doc.id}
                                  className={`inline-flex items-center gap-1 px-2 py-1 text-xs rounded-full ${
                                    doc.status === 'completed'
                                      ? 'bg-green-100 text-green-700'
                                      : doc.status === 'processing'
                                      ? 'bg-yellow-100 text-yellow-700'
                                      : 'bg-gray-100 text-gray-700'
                                  }`}
                                >
                                  <FileText className="w-3 h-3" />
                                  {doc.original_filename.length > 20 
                                    ? doc.original_filename.substring(0, 20) + '...' 
                                    : doc.original_filename}
                                </span>
                              ))}
                              {caseItem.documents.length > 5 && (
                                <span className="text-xs text-gray-500">+{caseItem.documents.length - 5} more</span>
                              )}
                            </div>
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Settings Tab */}
            {activeTab === 'settings' && (
              <div>
                <h3 className="text-lg font-bold text-gray-900 mb-4">Settings</h3>
                <div className="space-y-4">
                  <div className="bg-gray-50 rounded-xl p-5">
                    <h4 className="font-semibold text-gray-900 text-sm mb-3">Processing Options</h4>
                    <div className="space-y-3">
                      {[
                        'Auto-analyze uploaded documents',
                        'Generate briefing note automatically',
                        'Show OCR confidence scores'
                      ].map((label, i) => (
                        <label key={i} className="flex items-center justify-between cursor-pointer">
                          <span className="text-sm text-gray-700">{label}</span>
                          <input type="checkbox" className="w-4 h-4 text-emerald-600 rounded border-gray-300 focus:ring-emerald-500" />
                        </label>
                      ))}
                    </div>
                  </div>

                  <div className="bg-gray-50 rounded-xl p-5">
                    <h4 className="font-semibold text-gray-900 text-sm mb-3">Notifications</h4>
                    <div className="space-y-3">
                      {[
                        'Email on document completion',
                        'Alert on processing errors'
                      ].map((label, i) => (
                        <label key={i} className="flex items-center justify-between cursor-pointer">
                          <span className="text-sm text-gray-700">{label}</span>
                          <input type="checkbox" className="w-4 h-4 text-emerald-600 rounded border-gray-300 focus:ring-emerald-500" />
                        </label>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  );
};

export default DashboardPage;
