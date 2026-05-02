import { useState, useEffect, useCallback } from 'react';
import { documentsAPI } from '../services/api';
import { Document } from '../types';
import { useNotification } from '../components/ui/Toast';

interface UseDocumentsOptions {
  autoRefresh?: boolean;
  refreshInterval?: number;
  filterCompleted?: boolean;
}

export function useDocuments(options: UseDocumentsOptions = {}) {
  const { 
    autoRefresh = false, 
    refreshInterval = 10000,
    filterCompleted = false 
  } = options;
  
  const [documents, setDocuments] = useState<Document[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const notification = useNotification();

  const fetchDocuments = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const data = await documentsAPI.list();
      const filtered = filterCompleted 
        ? data.filter((doc: Document) => doc.status === 'completed')
        : data;
      setDocuments(filtered);
    } catch (err: any) {
      const errorMsg = err.response?.data?.detail || 'Failed to fetch documents';
      setError(errorMsg);
      notification.error('Failed to Load Documents', errorMsg);
    } finally {
      setLoading(false);
    }
  }, [filterCompleted, notification]);

  const deleteDocument = useCallback(async (id: number, filename?: string) => {
    try {
      await documentsAPI.delete(id);
      setDocuments(prev => prev.filter(doc => doc.id !== id));
      notification.success(
        'Document Deleted',
        filename ? `"${filename}" has been removed` : 'Document and all related data removed'
      );
      return true;
    } catch (err: any) {
      const errorMsg = err.response?.data?.detail || 'Failed to delete document';
      setError(errorMsg);
      notification.error('Delete Failed', errorMsg);
      return false;
    }
  }, [notification]);

  useEffect(() => {
    fetchDocuments();
  }, [fetchDocuments]);

  useEffect(() => {
    if (!autoRefresh) return;
    
    const interval = setInterval(fetchDocuments, refreshInterval);
    return () => clearInterval(interval);
  }, [autoRefresh, refreshInterval, fetchDocuments]);

  return {
    documents,
    loading,
    error,
    refresh: fetchDocuments,
    deleteDocument,
  };
}

