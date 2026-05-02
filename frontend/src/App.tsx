// frontend/src/App.tsx
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import { AuthProvider, useAuth } from './auth';
import { LoginPage, DashboardPage } from './pages';
import { LoadingSpinner, NotificationProvider } from './components';

// Protected Route Component
const PrivateRoute: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { isAuthenticated, loading } = useAuth();
  
  if (loading) {
    return <LoadingSpinner fullScreen text="Loading..." />;
  }
  
  return isAuthenticated ? <>{children}</> : <Navigate to="/login" />;
};

// App Initializer - handles loading state
const AppInitializer: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { loading } = useAuth();
  
  if (loading) {
    return <LoadingSpinner fullScreen text="Initializing..." />;
  }
  
  return <>{children}</>;
};

function AppRoutes() {
  const { isAuthenticated } = useAuth();

  return (
    <Routes>
      <Route 
        path="/login" 
        element={!isAuthenticated ? <LoginPage /> : <Navigate to="/dashboard" />} 
      />
      <Route 
        path="/dashboard" 
        element={
          <PrivateRoute>
            <DashboardPage />
          </PrivateRoute>
        } 
      />
      <Route 
        path="/" 
        element={<Navigate to={isAuthenticated ? '/dashboard' : '/login'} />} 
      />
    </Routes>
  );
}

function App() {
  return (
    <NotificationProvider>
    <AuthProvider>
      <Router>
        <AppInitializer>
          <AppRoutes />
        </AppInitializer>
      </Router>
    </AuthProvider>
    </NotificationProvider>
  );
}

export default App;
