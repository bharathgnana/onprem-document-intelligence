import React from 'react';
import { FileText, Loader, CheckCircle, XCircle } from 'lucide-react';
import { useUpload } from '../../hooks';
import { Button } from '../ui';

interface UploadTabProps {
  onUploadSuccess: (count: number) => void;
}

export const UploadTab: React.FC<UploadTabProps> = ({ onUploadSuccess }) => {
  const {
    files,
    uploading,
    isDragActive,
    hasPendingFiles,
    getRootProps,
    getInputProps,
    uploadFiles,
    removeFile,
    clearFiles,
  } = useUpload();

  const formatFileSize = (bytes: number) => {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
  };

  const handleUpload = async () => {
    const count = await uploadFiles();
    if (count > 0) {
      onUploadSuccess(count);
    }
  };

  return (
    <div>
      <h3 className="text-2xl font-bold text-gray-900 mb-6">Upload Documents</h3>
      
      <div className="space-y-6">
        {/* File Upload Area */}
        <div
          {...getRootProps()}
          className={`
            relative border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-all
            ${isDragActive
              ? 'border-indigo-500 bg-indigo-50'
              : 'border-gray-300 hover:border-indigo-500 hover:bg-gray-50'
            }
          `}
        >
          <input {...getInputProps()} />
          <div className="text-5xl mb-3">📁</div>
          <h4 className="text-lg font-semibold text-gray-900 mb-2">
            {isDragActive ? 'Drop files here...' : 'Drop your documents here'}
          </h4>
          <p className="text-gray-600 mb-4">
            or click to browse. Supported: PDF, Images (PNG, JPG, TIFF)
          </p>
          <Button variant="primary">Choose Files</Button>
        </div>

        {/* File Details */}
        {files.length > 0 && (
          <div className="space-y-3">
            <h4 className="font-semibold text-gray-900">Selected Files:</h4>
            {files.map((item, idx) => (
              <div 
                key={idx} 
                className="flex justify-between items-center p-3 bg-gray-50 rounded-lg"
              >
                <div className="flex items-center gap-3">
                  <FileText className="w-5 h-5 text-gray-400" />
                  <div>
                    <p className="font-medium text-gray-900">{item.file.name}</p>
                    <p className="text-sm text-gray-600">{formatFileSize(item.file.size)}</p>
                  </div>
                </div>
                <div className="flex items-center gap-3">
                  {item.status === 'uploading' && (
                    <div className="flex items-center gap-2">
                      <Loader className="w-4 h-4 text-indigo-600 animate-spin" />
                      <span className="text-sm text-indigo-600">{item.progress}%</span>
                    </div>
                  )}
                  {item.status === 'success' && (
                    <CheckCircle className="w-5 h-5 text-green-500" />
                  )}
                  {item.status === 'error' && (
                    <XCircle className="w-5 h-5 text-red-500" />
                  )}
                  {item.status === 'pending' && (
                    <button 
                      onClick={() => removeFile(idx)} 
                      className="text-red-600 hover:text-red-700"
                    >
                      ✕
                    </button>
                  )}
                </div>
              </div>
            ))}
            <div className="flex space-x-3 pt-4">
              <Button 
                onClick={handleUpload}
                disabled={!hasPendingFiles}
                loading={uploading}
              >
                ⬆️ Upload & Process
              </Button>
              <Button variant="secondary" onClick={clearFiles}>
                Cancel
              </Button>
            </div>
          </div>
        )}

        {/* Supported languages info */}
        <div className="mt-6 p-4 bg-gray-50 rounded-xl">
          <p className="font-semibold text-gray-700 mb-3">Supported languages:</p>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-sm text-gray-600">
            <div>• English</div>
            <div>• Hindi (हिंदी)</div>
            <div>• Bengali (বাংলা)</div>
            <div>• Odia (ଓଡ଼ିଆ)</div>
          </div>
        </div>
      </div>
    </div>
  );
};

