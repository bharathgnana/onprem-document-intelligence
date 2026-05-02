import React from 'react';
import { DocumentStatus, STATUS_BADGES } from '../../types';

interface BadgeProps {
  status: DocumentStatus;
}

export const StatusBadge: React.FC<BadgeProps> = ({ status }) => {
  const config = STATUS_BADGES[status] || STATUS_BADGES.pending;
  
  return (
    <span 
      className={`inline-block px-3 py-1 rounded-full text-xs font-semibold ${config.bg} ${config.text}`}
    >
      {config.label}
    </span>
  );
};

interface CustomBadgeProps {
  children: React.ReactNode;
  variant?: 'default' | 'success' | 'warning' | 'error' | 'info';
}

const badgeVariants = {
  default: 'bg-gray-100 text-gray-800',
  success: 'bg-green-100 text-green-800',
  warning: 'bg-yellow-100 text-yellow-800',
  error: 'bg-red-100 text-red-800',
  info: 'bg-blue-100 text-blue-800',
};

export const Badge: React.FC<CustomBadgeProps> = ({ children, variant = 'default' }) => {
  return (
    <span className={`inline-block px-3 py-1 rounded-full text-xs font-semibold ${badgeVariants[variant]}`}>
      {children}
    </span>
  );
};

