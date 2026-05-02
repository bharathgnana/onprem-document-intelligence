// frontend/src/auth/AuthContext.tsx
import React, { createContext, useContext, useState, useEffect, useCallback } from 'react';
import api from '../api/axios';

interface User {
  username: string;
  email?: string;
}

interface AuthContextType {
  user: User | null;
  token: string | null;
  isAuthenticated: boolean;
  loading: boolean;
  login: (username: string, password: string) => Promise<void>;
  logout: () => void;
}

const AuthContext = createContext<AuthContextType | null>(null);

export const useAuth = (): AuthContextType => {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
};

interface AuthProviderProps {
  children: React.ReactNode;
}

export const AuthProvider: React.FC<AuthProviderProps> = ({ children }) => {
  const [user, setUser] = useState<User | null>(null);
  const [token, setToken] = useState<string | null>(() => {
    return localStorage.getItem('auth-token');
  });
  const [loading, setLoading] = useState(true);

  const isAuthenticated = !!token;

  const clearAllAuthData = useCallback(() => {
    setUser(null);
    setToken(null);
    localStorage.removeItem('auth-token');
    localStorage.removeItem('auth-storage');
  }, []);

  const login = async (username: string, password: string): Promise<void> => {
    try {
      const params = new URLSearchParams();
      params.append('username', username);
      params.append('password', password);

      const response = await api.post('/token', params, {
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      });

      const { access_token } = response.data;
      
      // Set token and user immediately
      setToken(access_token);
      localStorage.setItem('auth-token', access_token);
      setUser({ username });
      
      // Don't set loading to false here - let the navigation handle it
    } catch (error: any) {
      clearAllAuthData();
      throw new Error(error.response?.data?.detail || 'Login failed');
    }
  };

  const logout = useCallback(() => {
    clearAllAuthData();
    window.location.href = '/login';
  }, [clearAllAuthData]);

  // Initialize auth state on mount
  useEffect(() => {
    const initAuth = async () => {
      const storedToken = localStorage.getItem('auth-token');
      if (storedToken) {
        // Set token immediately to avoid race condition
        setToken(storedToken);
        setUser({ username: 'User' });
        
        // Verify token in background (don't block if it fails)
        try {
          await api.get('/statistics', {
            headers: { Authorization: `Bearer ${storedToken}` }
          });
        } catch (error: any) {
          // Only clear auth if it's a 401 (unauthorized), not network errors
          if (error.response?.status === 401) {
            clearAllAuthData();
          }
          // For other errors (network, CORS, etc.), keep the token
        }
      }
      setLoading(false);
    };

    initAuth();
  }, [clearAllAuthData]);

  const value: AuthContextType = {
    user,
    token,
    isAuthenticated,
    loading,
    login,
    logout,
  };

  return (
    <AuthContext.Provider value={value}>
      {children}
    </AuthContext.Provider>
  );
};

export default AuthContext;

