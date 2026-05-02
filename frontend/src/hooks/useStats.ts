import { useState, useEffect, useCallback } from 'react';
import { statsAPI } from '../services/api';
import { Stats } from '../types';

interface UseStatsOptions {
  autoRefresh?: boolean;
  refreshInterval?: number;
}

export function useStats(options: UseStatsOptions = {}) {
  const { autoRefresh = true, refreshInterval = 30000 } = options;
  
  const [stats, setStats] = useState<Stats | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchStats = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const data = await statsAPI.getStats();
      setStats(data);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to fetch statistics');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchStats();
  }, [fetchStats]);

  useEffect(() => {
    if (!autoRefresh) return;
    
    const interval = setInterval(fetchStats, refreshInterval);
    return () => clearInterval(interval);
  }, [autoRefresh, refreshInterval, fetchStats]);

  // Computed values
  const successRate = stats && stats.total_documents > 0
    ? ((stats.completed / stats.total_documents) * 100).toFixed(1)
    : '0';

  return {
    stats,
    loading,
    error,
    refresh: fetchStats,
    successRate,
  };
}

