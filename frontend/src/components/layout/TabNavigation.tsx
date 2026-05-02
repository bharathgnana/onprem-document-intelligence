import React from 'react';
import { DashboardTab } from '../../types';

interface Tab {
  id: DashboardTab;
  label: string;
  icon: string;
}

const TABS: Tab[] = [
  { id: 'upload', label: 'Upload Document', icon: '📤' },
  { id: 'analysis', label: 'Document Analysis', icon: '🔍' },
  { id: 'history', label: 'Processing History', icon: '📋' },
  { id: 'settings', label: 'Settings', icon: '⚙️' },
];

interface TabNavigationProps {
  activeTab: DashboardTab;
  onTabChange: (tab: DashboardTab) => void;
}

export const TabNavigation: React.FC<TabNavigationProps> = ({ activeTab, onTabChange }) => {
  return (
    <div className="border-b border-gray-200">
      <nav className="flex space-x-2 p-4 overflow-x-auto">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            onClick={() => onTabChange(tab.id)}
            className={`
              px-4 py-3 font-medium cursor-pointer transition-all whitespace-nowrap
              border-b-2
              ${activeTab === tab.id
                ? 'border-indigo-600 text-indigo-600'
                : 'border-transparent text-gray-500 hover:text-gray-700'
              }
            `}
          >
            {tab.icon} {tab.label}
          </button>
        ))}
      </nav>
    </div>
  );
};

