"""
LLM Service - Unified abstraction layer for LLM access.

Supports:
- Ollama: Local on-premise inference (primary)
- TensorRT-LLM: Vision models for OCR (optional)
- Groq: API fallback (optional)
"""
import asyncio
import logging
import httpx
from typing import Optional, Dict, Any, List, AsyncGenerator
from enum import Enum
from dataclasses import dataclass

logger = logging.getLogger(__name__)


class LLMProvider(Enum):
    """Available LLM providers"""
    OLLAMA = "ollama"
    TRTLLM = "trtllm"
    GROQ = "groq"


class LLMService:
    """
    Unified LLM Service that abstracts multiple model providers:
    - Ollama: Local on-premise inference (primary)
    - TensorRT-LLM: Vision models for OCR (optional)
    - Groq: API fallback (optional)
    """
    
    def __init__(self):
        self._ollama_client = None
        self._trtllm_service = None
        self._provider: LLMProvider = LLMProvider.OLLAMA
        self._initialized = False
        self._settings = None
        
    async def initialize(self, settings=None) -> bool:
        """Initialize the LLM service."""
        if settings is None:
            from app.config import settings as app_settings
            settings = app_settings
        
        self._settings = settings
        
        # Try Ollama first
        try:
            ollama_url = f"http://{settings.OLLAMA_HOST}:{settings.OLLAMA_PORT}"
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{ollama_url}/api/tags")
                if response.status_code == 200:
                    self._ollama_client = ollama_url
                    self._provider = LLMProvider.OLLAMA
                    logger.info(f"Ollama initialized at {ollama_url}")
                    self._initialized = True
                    return True
        except Exception as e:
            logger.warning(f"Failed to initialize Ollama: {e}")
        
        # Try TRT-LLM
        if getattr(settings, 'TRTLLM_ENABLED', False):
            try:
                from app.trtllm_service import trtllm_service
                await trtllm_service.initialize(settings)
                if trtllm_service.is_available:
                    self._trtllm_service = trtllm_service
                    self._provider = LLMProvider.TRTLLM
                    logger.info("TensorRT-LLM initialized")
                    self._initialized = True
                    return True
            except Exception as e:
                logger.warning(f"Failed to initialize TRT-LLM: {e}")
        
        # Fallback to Groq
        if getattr(settings, 'GROQ_API_KEY', None):
            self._provider = LLMProvider.GROQ
            logger.info("Using Groq API as fallback")
            self._initialized = True
            return True
        
        logger.error("No LLM provider available!")
        return False
    
    @property
    def provider(self) -> LLMProvider:
        return self._provider
    
    @property
    def is_local(self) -> bool:
        return self._provider in [LLMProvider.OLLAMA, LLMProvider.TRTLLM]
    
    async def get_chat_llm(self):
        """Get a LangChain-compatible chat LLM instance."""
        if not self._initialized:
            await self.initialize()
        
        if self._provider == LLMProvider.OLLAMA:
            try:
                from langchain_ollama import ChatOllama
                return ChatOllama(
                    model=self._settings.OLLAMA_MODEL,
                    base_url=self._ollama_client,
                    temperature=0.1,
                    num_predict=4096,
                )
            except ImportError:
                logger.error("langchain_ollama not installed")
        
        if self._provider == LLMProvider.TRTLLM:
            try:
                from langchain_openai import ChatOpenAI
                return ChatOpenAI(
                    model=self._settings.TRTLLM_VISION_MODEL,
                    base_url=f"http://{self._settings.TRTLLM_HOST}:{self._settings.TRTLLM_PORT}/v1",
                    api_key="not-needed",
                    temperature=0.1,
                    max_tokens=4096,
                )
            except ImportError:
                logger.error("langchain_openai not installed")
        
        # Groq fallback
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=self._settings.GROQ_ANALYSIS_MODEL,
            temperature=0.1,
            timeout=120,
            max_tokens=32768,
            api_key=self._settings.GROQ_API_KEY
        )
    
    async def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
        model_type: str = "analysis"
    ) -> str:
        """Generate text completion."""
        if not self._initialized:
            await self.initialize()
        
        if self._provider == LLMProvider.OLLAMA and self._ollama_client:
            return await self._ollama_generate(
                prompt=prompt,
                system=system,
                temperature=temperature,
                max_tokens=max_tokens
            )
        
        if self._provider == LLMProvider.TRTLLM and self._trtllm_service:
            return await self._trtllm_service.generate(
                prompt=prompt,
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
                model_type="text"
            )
        
        # Groq fallback
        from groq import AsyncGroq
        client = AsyncGroq(api_key=self._settings.GROQ_API_KEY)
        
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        
        response = await client.chat.completions.create(
            model=self._settings.GROQ_ANALYSIS_MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return response.choices[0].message.content
    
    async def _ollama_generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096
    ) -> str:
        """Generate using Ollama API."""
        async with httpx.AsyncClient(timeout=300.0) as client:
            payload = {
                "model": self._settings.OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            }
            if system:
                payload["system"] = system
            
            response = await client.post(
                f"{self._ollama_client}/api/generate",
                json=payload
            )
            response.raise_for_status()
            return response.json().get("response", "")
    
    async def vision_generate(
        self,
        prompt: str,
        image_base64: str,
        temperature: float = 0.1,
        max_tokens: int = 2048
    ) -> str:
        """Generate from image using vision model."""
        if not self._initialized:
            await self.initialize()
        
        # Use Ollama vision model
        if self._provider == LLMProvider.OLLAMA and self._ollama_client:
            vision_model = getattr(self._settings, 'OLLAMA_VISION_MODEL', 'llama3.2-vision:11b')
            async with httpx.AsyncClient(timeout=300.0) as client:
                response = await client.post(
                    f"{self._ollama_client}/api/generate",
                    json={
                        "model": vision_model,
                        "prompt": prompt,
                        "images": [image_base64],
                        "stream": False,
                        "options": {
                            "temperature": temperature,
                            "num_predict": max_tokens
                        }
                    }
                )
                response.raise_for_status()
                return response.json().get("response", "")
        
        # TRT-LLM vision
        if self._trtllm_service:
            return await self._trtllm_service.vision_generate(
                prompt=prompt,
                image_base64=image_base64,
                temperature=temperature,
                max_tokens=max_tokens
            )
        
        raise RuntimeError("No vision model available")
    
    async def stream_generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 4096
    ) -> AsyncGenerator[str, None]:
        """Stream text generation."""
        if not self._initialized:
            await self.initialize()
        
        if self._provider == LLMProvider.OLLAMA and self._ollama_client:
            async with httpx.AsyncClient(timeout=300.0) as client:
                payload = {
                    "model": self._settings.OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": True,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens
                    }
                }
                if system:
                    payload["system"] = system
                
                async with client.stream(
                    "POST",
                    f"{self._ollama_client}/api/generate",
                    json=payload
                ) as response:
                    async for line in response.aiter_lines():
                        if line:
                            import json
                            data = json.loads(line)
                            if "response" in data:
                                yield data["response"]
        else:
            # Fallback to non-streaming
            result = await self.generate(prompt, system, temperature, max_tokens)
            yield result
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about current model configuration."""
        return {
            "provider": self._provider.value,
            "initialized": self._initialized,
            "is_local": self.is_local,
            "ollama_url": self._ollama_client if self._provider == LLMProvider.OLLAMA else None,
            "model": getattr(self._settings, 'OLLAMA_MODEL', 'unknown') if self._settings else 'unknown'
        }


# Global singleton
llm_service = LLMService()
