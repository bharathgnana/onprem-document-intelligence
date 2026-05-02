import React, { createContext, useContext, useState, useCallback, useEffect } from 'react';
import { CheckCircle, XCircle, AlertTriangle, Info, X, Loader2 } from 'lucide-react';

// Toast types
export type ToastType = 'success' | 'error' | 'warning' | 'info' | 'processing';

export interface Toast {
  id: string;
  type: ToastType;
  title: string;
  message?: string;
  duration?: number;
  persistent?: boolean;
}

interface ToastContextType {
  toasts: Toast[];
  addToast: (toast: Omit<Toast, 'id'>) => string;
  removeToast: (id: string) => void;
  updateToast: (id: string, updates: Partial<Toast>) => void;
  // Convenience methods
  success: (title: string, message?: string) => string;
  error: (title: string, message?: string) => string;
  warning: (title: string, message?: string) => string;
  info: (title: string, message?: string) => string;
  processing: (title: string, message?: string) => string;
}

const ToastContext = createContext<ToastContextType | undefined>(undefined);

// Icon mapping with colors
const iconConfig = {
  success: { 
    icon: CheckCircle, 
    bgClass: 'bg-emerald-500/10 border-emerald-500/30',
    iconClass: 'text-emerald-400',
    barClass: 'bg-emerald-500'
  },
  error: { 
    icon: XCircle, 
    bgClass: 'bg-red-500/10 border-red-500/30',
    iconClass: 'text-red-400',
    barClass: 'bg-red-500'
  },
  warning: { 
    icon: AlertTriangle, 
    bgClass: 'bg-amber-500/10 border-amber-500/30',
    iconClass: 'text-amber-400',
    barClass: 'bg-amber-500'
  },
  info: { 
    icon: Info, 
    bgClass: 'bg-blue-500/10 border-blue-500/30',
    iconClass: 'text-blue-400',
    barClass: 'bg-blue-500'
  },
  processing: { 
    icon: Loader2, 
    bgClass: 'bg-violet-500/10 border-violet-500/30',
    iconClass: 'text-violet-400 animate-spin',
    barClass: 'bg-violet-500'
  },
};

// Individual Toast component
const ToastItem: React.FC<{ 
  toast: Toast; 
  onRemove: () => void;
  index: number;
}> = ({ toast, onRemove, index }) => {
  const [isVisible, setIsVisible] = useState(false);
  const [isLeaving, setIsLeaving] = useState(false);
  const [progress, setProgress] = useState(100);
  
  const config = iconConfig[toast.type];
  const Icon = config.icon;
  const duration = toast.duration ?? 5000;

  useEffect(() => {
    // Animate in
    requestAnimationFrame(() => setIsVisible(true));
    
    // Progress bar animation
    if (!toast.persistent && duration > 0) {
      const startTime = Date.now();
      const interval = setInterval(() => {
        const elapsed = Date.now() - startTime;
        const remaining = Math.max(0, 100 - (elapsed / duration) * 100);
        setProgress(remaining);
        
        if (remaining <= 0) {
          clearInterval(interval);
        }
      }, 50);
      
      return () => clearInterval(interval);
    }
  }, [duration, toast.persistent]);

  useEffect(() => {
    if (!toast.persistent && duration > 0) {
      const timer = setTimeout(() => {
        handleRemove();
      }, duration);
      return () => clearTimeout(timer);
    }
  }, [duration, toast.persistent]);

  const handleRemove = () => {
    setIsLeaving(true);
    setTimeout(onRemove, 300);
  };

  return (
    <div
      className={`
        relative overflow-hidden
        w-[380px] max-w-[calc(100vw-2rem)]
        backdrop-blur-xl border rounded-xl shadow-glass-lg
        transform transition-all duration-300 ease-out
        ${config.bgClass}
        ${isVisible && !isLeaving ? 'translate-x-0 opacity-100' : 'translate-x-full opacity-0'}
      `}
      style={{ 
        transitionDelay: `${index * 50}ms`,
      }}
    >
      {/* Progress bar */}
      {!toast.persistent && (
        <div className="absolute bottom-0 left-0 right-0 h-1 bg-slate-800/50">
          <div 
            className={`h-full transition-all duration-100 ease-linear ${config.barClass}`}
            style={{ width: `${progress}%` }}
          />
        </div>
      )}
      
      <div className="flex items-start gap-3 p-4">
        {/* Icon */}
        <div className={`flex-shrink-0 mt-0.5 ${config.iconClass}`}>
          <Icon size={22} strokeWidth={2} />
        </div>
        
        {/* Content */}
        <div className="flex-1 min-w-0">
          <h4 className="font-heading font-semibold text-white text-sm">
            {toast.title}
          </h4>
          {toast.message && (
            <p className="mt-1 text-sm text-slate-300 leading-relaxed">
              {toast.message}
            </p>
          )}
        </div>
        
        {/* Close button */}
        <button
          onClick={handleRemove}
          className="flex-shrink-0 p-1 rounded-lg text-slate-400 hover:text-white hover:bg-white/10 transition-colors"
        >
          <X size={16} />
        </button>
      </div>
    </div>
  );
};

// Toast Container
export const ToastContainer: React.FC<{ toasts: Toast[]; removeToast: (id: string) => void }> = ({ 
  toasts, 
  removeToast 
}) => {
  return (
    <div className="fixed top-4 right-4 z-[9999] flex flex-col gap-3 pointer-events-none">
      {toasts.map((toast, index) => (
        <div key={toast.id} className="pointer-events-auto">
          <ToastItem 
            toast={toast} 
            onRemove={() => removeToast(toast.id)}
            index={index}
          />
        </div>
      ))}
    </div>
  );
};

// Provider component
export const NotificationProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [toasts, setToasts] = useState<Toast[]>([]);

  const generateId = () => `toast_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;

  const addToast = useCallback((toast: Omit<Toast, 'id'>): string => {
    const id = generateId();
    setToasts(prev => [...prev, { ...toast, id }]);
    return id;
  }, []);

  const removeToast = useCallback((id: string) => {
    setToasts(prev => prev.filter(t => t.id !== id));
  }, []);

  const updateToast = useCallback((id: string, updates: Partial<Toast>) => {
    setToasts(prev => prev.map(t => t.id === id ? { ...t, ...updates } : t));
  }, []);

  // Convenience methods
  const success = useCallback((title: string, message?: string) => {
    return addToast({ type: 'success', title, message, duration: 4000 });
  }, [addToast]);

  const error = useCallback((title: string, message?: string) => {
    return addToast({ type: 'error', title, message, duration: 6000 });
  }, [addToast]);

  const warning = useCallback((title: string, message?: string) => {
    return addToast({ type: 'warning', title, message, duration: 5000 });
  }, [addToast]);

  const info = useCallback((title: string, message?: string) => {
    return addToast({ type: 'info', title, message, duration: 4000 });
  }, [addToast]);

  const processing = useCallback((title: string, message?: string) => {
    return addToast({ type: 'processing', title, message, persistent: true });
  }, [addToast]);

  return (
    <ToastContext.Provider value={{ 
      toasts, 
      addToast, 
      removeToast, 
      updateToast,
      success,
      error,
      warning,
      info,
      processing
    }}>
      {children}
      <ToastContainer toasts={toasts} removeToast={removeToast} />
    </ToastContext.Provider>
  );
};

// Hook to use notifications (throws if not in provider)
export const useNotification = (): ToastContextType => {
  const context = useContext(ToastContext);
  if (!context) {
    throw new Error('useNotification must be used within a NotificationProvider');
  }
  return context;
};

// Safe hook that returns null if not in provider (for optional notification support)
export const useNotificationSafe = (): ToastContextType | null => {
  const context = useContext(ToastContext);
  return context ?? null;  // Convert undefined to null
};

export default NotificationProvider;
