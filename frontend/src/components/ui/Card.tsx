import React from 'react';

interface CardProps {
  children: React.ReactNode;
  className?: string;
  hover?: boolean;
  padding?: 'none' | 'sm' | 'md' | 'lg';
}

const paddingStyles = {
  none: '',
  sm: 'p-4',
  md: 'p-6',
  lg: 'p-8',
};

export const Card: React.FC<CardProps> = ({ 
  children, 
  className = '', 
  hover = false,
  padding = 'md' 
}) => {
  return (
    <div 
      className={`
        bg-white rounded-xl shadow-sm
        ${hover ? 'hover:shadow-md transition-shadow' : ''}
        ${paddingStyles[padding]}
        ${className}
      `}
    >
      {children}
    </div>
  );
};

interface StatCardProps {
  title: string;
  value: string | number;
  subtitle?: string;
  subtitleColor?: 'green' | 'blue' | 'red' | 'gray';
  icon: string;
  loading?: boolean;
}

const subtitleColors = {
  green: 'text-green-600',
  blue: 'text-blue-600',
  red: 'text-red-600',
  gray: 'text-gray-600',
};

export const StatCard: React.FC<StatCardProps> = ({
  title,
  value,
  subtitle,
  subtitleColor = 'green',
  icon,
  loading = false,
}) => {
  return (
    <Card hover>
      <div className="flex justify-between items-start">
        <div>
          <p className="text-gray-600 text-sm font-medium">{title}</p>
          <p className="text-3xl font-bold text-gray-900 mt-2">
            {loading ? '...' : value}
          </p>
          {subtitle && (
            <p className={`text-xs mt-1 ${subtitleColors[subtitleColor]}`}>
              {subtitle}
            </p>
          )}
        </div>
        <div className="text-3xl">{icon}</div>
      </div>
    </Card>
  );
};

