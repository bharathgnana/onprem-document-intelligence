// Document types
export interface Document {
  id: number;
  filename: string;
  original_filename: string;
  file_size: number;
  status: DocumentStatus;
  page_count?: number;
  language_detected?: string;
  ocr_confidence?: number;
  uploaded_at: string;
  processed_at?: string;
  // Case association
  case_id?: number;
  case_name?: string;
}

export type DocumentStatus = 'pending' | 'processing' | 'completed' | 'failed';

// Statistics types
export interface Stats {
  total_documents: number;
  pending: number;
  processing: number;
  completed: number;
  failed: number;
  total_pages_processed: number;
}

// Upload types
export interface UploadedFile {
  file: File;
  status: 'pending' | 'uploading' | 'success' | 'error';
  message?: string;
  progress?: number;
}

// Chat types
export interface ChatMessage {
  role: 'user' | 'assistant' | 'agent';
  content: string;
  timestamp?: string;
  agentType?: 'query_enhancer' | 'response_normalizer' | 'system';
  agentData?: {
    original_query?: string;
    enhanced_query?: string;
    acronyms_found?: Array<{ acronym: string; expansion: string }>;
    acronyms_applied?: Array<{ acronym: string; fullword: string; mentions: number }>;
    glossary?: string;
  };
}

// Acronym Intelligence Types
export interface AcronymAgentStep {
  agent: string;
  step: string;
  status: 'processing' | 'completed' | 'error';
  details?: Record<string, any>;
  duration_ms?: number;
}

export interface AcronymInfo {
  acronym: string;
  expansion?: string;
  fullword?: string;
  category?: string;
  mentions?: number;
  confidence?: number;
}

export interface AcronymProcessing {
  enabled: boolean;
  query_enhanced: boolean;
  original_query?: string;
  enhanced_query?: string;
  acronyms_in_query?: AcronymInfo[];
  acronyms_in_response?: AcronymInfo[];
  glossary?: string;
  agent_steps?: AcronymAgentStep[];
}

export interface DisplayMessage extends ChatMessage {
  id: string;
  isLoading?: boolean;
  acronymProcessing?: AcronymProcessing;
}

export interface DocumentConversation {
  document: Document;
  messages: DisplayMessage[];
}

// Settings types
export interface UserSettings {
  autoAnalysis: boolean;
  autoBriefing: boolean;
  showOcrConfidence: boolean;
  emailOnComplete: boolean;
  alertOnError: boolean;
}

// Tab types
export type DashboardTab = 'upload' | 'analysis' | 'history' | 'cases' | 'settings';

// Case types (Multi-document support)
export interface CaseDocumentSummary {
  id: number;
  original_filename: string;
  status: DocumentStatus;
  page_count?: number;
  uploaded_at?: string;
}

export interface Case {
  id: number;
  name: string;
  description?: string;
  case_number?: string;
  created_by: string;
  created_at: string;
  updated_at?: string;
  document_count: number;
  completed_count: number;
  documents: CaseDocumentSummary[];
}

export interface CaseConversation {
  case: Case;
  messages: DisplayMessage[];
}

// Status badge configuration
export interface StatusBadgeConfig {
  bg: string;
  text: string;
  label: string;
}

export const STATUS_BADGES: Record<DocumentStatus, StatusBadgeConfig> = {
  pending: { bg: 'bg-yellow-100', text: 'text-yellow-800', label: 'Pending' },
  processing: { bg: 'bg-yellow-100', text: 'text-yellow-800', label: 'Processing' },
  completed: { bg: 'bg-green-100', text: 'text-green-800', label: 'Completed' },
  failed: { bg: 'bg-red-100', text: 'text-red-800', label: 'Failed' },
};

