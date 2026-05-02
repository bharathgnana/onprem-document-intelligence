import axios from 'axios'
import { useAuthStore } from '../store/authStore'

const API_BASE_URL = import.meta.env.VITE_API_URL || '/api'

export const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
})

// Request interceptor to add auth token
api.interceptors.request.use(
  (config) => {
    const token = useAuthStore.getState().token
    if (token) {
      config.headers.Authorization = `Bearer ${token}`
    }
    return config
  },
  (error) => Promise.reject(error)
)

// Response interceptor for error handling
api.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response?.status === 401) {
      useAuthStore.getState().logout()
      window.location.href = '/login'
    }
    return Promise.reject(error)
  }
)

export const authAPI = {
  login: async (username: string, password: string) => {
    const params = new URLSearchParams();
    params.append('username', username);
    params.append('password', password);

    const response = await api.post('/token', params, {
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    });
    return response.data;
  },

  getCurrentUser: async () => {
    const response = await api.get('/me')
    return response.data
  },
}

export const documentsAPI = {
  upload: async (file: File) => {
    const formData = new FormData()
    formData.append('file', file)
    const response = await api.post('/documents/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    })
    return response.data
  },

  list: async (skip = 0, limit = 100) => {
    const response = await api.get(`/documents?skip=${skip}&limit=${limit}`)
    return response.data?.documents ?? response.data
  },

  get: async (id: number) => {
    const response = await api.get(`/documents/${id}`)
    return response.data
  },

  delete: async (id: number) => {
    const response = await api.delete(`/documents/${id}`)
    return response.data
  },
}

export const searchAPI = {
  search: async (query: string, limit = 10) => {
    const response = await api.post('/search', { query, limit })
    return response.data
  },

  queryLLM: async (query: string, documentId?: number, useRAG = true) => {
    const response = await api.post('/query', {
      query,
      document_id: documentId,
      use_rag: useRAG,
    })
    return response.data
  },
}

export const analysisAPI = {
  analyze: async (documentId: number, customPrompt?: string) => {
    const response = await api.post(`/analyze`, {
      document_id: documentId,
      custom_prompt: customPrompt,
    })
    return response.data
  },
}

export interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
  timestamp?: string
}

export interface ChatResponse {
  response: string
  document_id: number
  document_name: string
  intent: string
  sources_used: boolean
  timestamp: string
  acronym_processing?: {
    enabled: boolean
    query_enhanced: boolean
    acronyms_in_query?: Array<{
      acronym: string
      expansion?: string
      category?: string
      confidence?: number
      was_corrected?: boolean
    }>
    acronyms_in_response?: Array<{
      acronym: string
      fullword?: string
      mentions?: number
      category?: string
    }>
    glossary?: string
    agent_steps?: Array<{
      agent: string
      step: string
      status: string
      details?: Record<string, unknown>
      duration_ms?: number
    }>
  }
}

export const chatAPI = {
  sendMessage: async (
    documentId: number,
    message: string,
    conversationHistory?: ChatMessage[]
  ): Promise<ChatResponse> => {
    const response = await api.post('/chat', {
      document_id: documentId,
      message: message,
      conversation_history: conversationHistory,
    })
    return response.data
  },
}

export const statsAPI = {
  getStats: async () => {
    const response = await api.get('/statistics')
    return response.data
  },
}
