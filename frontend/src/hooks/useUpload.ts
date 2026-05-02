import { useState, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { documentsAPI } from '../services/api';
import { UploadedFile } from '../types';
import { useNotification } from '../components/ui/Toast';

export function useUpload(onSuccess?: () => void) {
  const [files, setFiles] = useState<UploadedFile[]>([]);
  const [uploading, setUploading] = useState(false);
  const notification = useNotification();

  const onDrop = useCallback((acceptedFiles: File[]) => {
    const newFiles: UploadedFile[] = acceptedFiles.map(file => ({
      file,
      status: 'pending',
      progress: 0
    }));
    setFiles(prev => [...prev, ...newFiles]);
    
    // Notify user about files added
    if (acceptedFiles.length === 1) {
      notification.info('File Added', `"${acceptedFiles[0].name}" ready to upload`);
    } else if (acceptedFiles.length > 1) {
      notification.info('Files Added', `${acceptedFiles.length} files ready to upload`);
    }
  }, [notification]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'application/pdf': ['.pdf'],
      'image/*': ['.png', '.jpg', '.jpeg', '.tiff']
    },
    maxSize: 524288000
  });

  const uploadFiles = useCallback(async () => {
    let successCount = 0;
    let errorCount = 0;
    setUploading(true);
    
    const pendingCount = files.filter(f => f.status === 'pending').length;
    
    // Show processing notification
    const processingId = notification.processing(
      'Processing Documents',
      `Uploading and analyzing ${pendingCount} document${pendingCount > 1 ? 's' : ''}...`
    );

    for (let i = 0; i < files.length; i++) {
      if (files[i].status !== 'pending') continue;

      setFiles(prev => {
        const updated = [...prev];
        updated[i] = { ...updated[i], status: 'uploading', progress: 0 };
        return updated;
      });

      try {
        const progressInterval = setInterval(() => {
          setFiles(prev => {
            const updated = [...prev];
            const currentProgress = updated[i]?.progress ?? 0;
            if (currentProgress < 90) {
              updated[i] = { ...updated[i], progress: currentProgress + 10 };
            }
            return updated;
          });
        }, 200);

        await documentsAPI.upload(files[i].file);
        clearInterval(progressInterval);

        setFiles(prev => {
          const updated = [...prev];
          updated[i] = { ...updated[i], status: 'success', progress: 100 };
          return updated;
        });
        successCount++;
      } catch (error: any) {
        setFiles(prev => {
          const updated = [...prev];
          updated[i] = {
            ...updated[i],
            status: 'error',
            message: error.response?.data?.detail || 'Upload failed',
            progress: 0
          };
          return updated;
        });
        errorCount++;
      }
    }

    setUploading(false);

    // Remove processing notification
    notification.removeToast(processingId);

    // Show completion notification
    if (successCount > 0 && errorCount === 0) {
      notification.success(
        'Documents Processed Successfully',
        `${successCount} document${successCount > 1 ? 's' : ''} uploaded and ready for analysis`
      );
      onSuccess?.();
      return successCount;
    } else if (successCount > 0 && errorCount > 0) {
      notification.warning(
        'Partial Upload Complete',
        `${successCount} succeeded, ${errorCount} failed`
      );
      onSuccess?.();
      return successCount;
    } else if (errorCount > 0) {
      notification.error(
        'Upload Failed',
        `Failed to process ${errorCount} document${errorCount > 1 ? 's' : ''}`
      );
    }
    
    return 0;
  }, [files, onSuccess, notification]);

  const removeFile = useCallback((index: number) => {
    setFiles(prev => prev.filter((_, i) => i !== index));
  }, []);

  const clearFiles = useCallback(() => {
    setFiles([]);
  }, []);

  const hasPendingFiles = files.some(f => f.status === 'pending');

  return {
    files,
    uploading,
    isDragActive,
    hasPendingFiles,
    getRootProps,
    getInputProps,
    uploadFiles,
    removeFile,
    clearFiles,
  };
}

