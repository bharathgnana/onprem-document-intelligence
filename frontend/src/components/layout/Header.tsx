import React from 'react';

interface HeaderProps {
  onLogout: () => void;
  userName?: string;
}

export const Header: React.FC<HeaderProps> = ({ onLogout, userName = 'User' }) => {
  return (
    <header className="bg-white shadow-sm sticky top-0 z-30">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
        <div className="flex justify-between items-center">
          <div className="flex items-center space-x-3">
            <div className="w-10 h-10 bg-gradient-to-br from-indigo-500 to-indigo-600 rounded-lg flex items-center justify-center text-white font-bold text-lg">
              📄
            </div>
            <h1 className="text-2xl font-bold text-gray-900">Document Intelligence</h1>
          </div>
          
          <div className="flex items-center space-x-4">
            <div className="hidden sm:flex items-center space-x-2 text-sm">
              <span className="text-gray-600">Status:</span>
              <span className="inline-block w-2 h-2 rounded-full bg-green-500"></span>
              <span className="text-green-600 font-medium">Connected</span>
            </div>
            
            <button className="flex items-center space-x-2 px-3 py-2 rounded-lg hover:bg-gray-100 transition-colors">
              <div className="w-8 h-8 rounded-full bg-indigo-500 flex items-center justify-center text-white text-sm font-bold">
                {userName.charAt(0).toUpperCase()}
              </div>
              <span className="text-sm font-medium text-gray-700">{userName}</span>
            </button>
            
            <button 
              onClick={onLogout}
              className="text-red-600 hover:text-red-700 font-medium transition-colors"
            >
              Logout
            </button>
          </div>
        </div>
      </div>
    </header>
  );
};

