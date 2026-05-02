import React from 'react';
import { useStats } from '../../hooks';
import { StatCard } from '../ui';

export const StatsCards: React.FC = () => {
  const { stats, loading, successRate } = useStats();

  return (
    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
      <StatCard
        title="Documents Processed"
        value={stats?.completed || 0}
        subtitle={`↑ ${stats?.processing || 0} processing`}
        subtitleColor="green"
        icon="📊"
        loading={loading}
      />
      
      <StatCard
        title="Total Documents"
        value={stats?.total_documents || 0}
        subtitle={`${stats?.pending || 0} pending`}
        subtitleColor="blue"
        icon="⚡"
        loading={loading}
      />
      
      <StatCard
        title="Success Rate"
        value={`${successRate}%`}
        subtitle="State-of-the-art OCR"
        subtitleColor="green"
        icon="✨"
        loading={loading}
      />
      
      <StatCard
        title="Pages Processed"
        value={stats?.total_pages_processed?.toLocaleString() || 0}
        subtitle={`${stats?.failed || 0} failed`}
        subtitleColor="blue"
        icon="💾"
        loading={loading}
      />
    </div>
  );
};

