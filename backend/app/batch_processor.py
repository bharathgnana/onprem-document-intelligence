"""
Batch Processor Service for background task processing.

Implements:
1. Request queueing with priority levels
2. Batch processing for embeddings
3. Background task execution with rate limiting
4. Async processing with callbacks

Target: Maximize throughput while maintaining P95 < 800ms for interactive queries
"""
import logging
import asyncio
import time
from typing import List, Dict, Any, Optional, Callable, Awaitable
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
import threading
import os

logger = logging.getLogger(__name__)

# Configuration
BATCH_SIZE = int(os.getenv("BATCH_PROCESSOR_SIZE", "32"))
BATCH_TIMEOUT_MS = int(os.getenv("BATCH_TIMEOUT_MS", "100"))  # Max wait before processing partial batch
MAX_QUEUE_SIZE = int(os.getenv("MAX_QUEUE_SIZE", "1000"))
INTERACTIVE_TIMEOUT_MS = int(os.getenv("INTERACTIVE_TIMEOUT_MS", "800"))  # P95 target


class Priority(Enum):
    """Task priority levels"""
    INTERACTIVE = 0  # User-facing, needs fast response
    HIGH = 1         # Important background task
    NORMAL = 2       # Regular background task
    LOW = 3          # Can wait, batch-friendly


@dataclass
class BatchTask:
    """A task in the processing queue"""
    id: str
    priority: Priority
    data: Any
    callback: Optional[Callable[[Any], Awaitable[None]]] = None
    created_at: float = field(default_factory=time.time)
    timeout_ms: float = 5000.0
    result: Any = None
    error: Optional[Exception] = None
    completed: bool = False
    _event: Optional[asyncio.Event] = field(default=None, repr=False)
    
    def _get_event(self) -> asyncio.Event:
        """Lazily create event to avoid issues outside async context"""
        if self._event is None:
            try:
                self._event = asyncio.Event()
            except RuntimeError:
                # No event loop running, create one
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._event = asyncio.Event()
        return self._event
    
    def complete(self, result: Any = None, error: Exception = None) -> None:
        """Mark task as completed"""
        self.result = result
        self.error = error
        self.completed = True
        try:
            self._get_event().set()
        except Exception:
            pass  # Event may not be set if no waiters
    
    async def wait(self, timeout: Optional[float] = None) -> Any:
        """Wait for task completion"""
        timeout = timeout or (self.timeout_ms / 1000)
        try:
            await asyncio.wait_for(self._get_event().wait(), timeout=timeout)
            if self.error:
                raise self.error
            return self.result
        except asyncio.TimeoutError:
            raise TimeoutError(f"Task {self.id} timed out after {timeout}s")


@dataclass
class BatchStats:
    """Statistics for batch processing"""
    total_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    batches_processed: int = 0
    avg_batch_size: float = 0.0
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    queue_depth: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_tasks": self.total_tasks,
            "completed_tasks": self.completed_tasks,
            "failed_tasks": self.failed_tasks,
            "batches_processed": self.batches_processed,
            "avg_batch_size": f"{self.avg_batch_size:.1f}",
            "avg_latency_ms": f"{self.avg_latency_ms:.1f}",
            "p95_latency_ms": f"{self.p95_latency_ms:.1f}",
            "queue_depth": self.queue_depth
        }


class EmbeddingBatchProcessor:
    """
    Batch processor specifically for embedding generation.
    
    Optimizations:
    - Batches small requests together for GPU efficiency
    - Prioritizes interactive requests
    - Uses cache to skip already-computed embeddings
    """
    
    def __init__(self):
        self._queue: deque[BatchTask] = deque(maxlen=MAX_QUEUE_SIZE)
        self._lock = asyncio.Lock()
        self._processing = False
        self._batch_size = BATCH_SIZE
        self._batch_timeout_ms = BATCH_TIMEOUT_MS
        self._stats = BatchStats()
        self._latencies: List[float] = []
        self._embedding_service = None  # Lazy loaded
        self._cache = None  # Lazy loaded
        self._processor_task: Optional[asyncio.Task] = None
        
        logger.info(f"Embedding batch processor initialized (batch_size={BATCH_SIZE}, timeout={BATCH_TIMEOUT_MS}ms)")
    
    def _get_services(self):
        """Lazy load services to avoid circular imports"""
        if self._embedding_service is None:
            from app.embedding_client import embedding_client
            from app.cache_service import embedding_cache
            self._embedding_service = embedding_client
            self._cache = embedding_cache
        return self._embedding_service, self._cache
    
    async def start(self):
        """Start the batch processor background task"""
        if self._processor_task is None or self._processor_task.done():
            self._processor_task = asyncio.create_task(self._process_loop())
            logger.info("Embedding batch processor started")
    
    async def stop(self):
        """Stop the batch processor"""
        if self._processor_task and not self._processor_task.done():
            self._processor_task.cancel()
            try:
                await self._processor_task
            except asyncio.CancelledError:
                pass
            logger.info("Embedding batch processor stopped")
    
    async def _process_loop(self):
        """Main processing loop"""
        while True:
            try:
                await self._process_batch()
                await asyncio.sleep(self._batch_timeout_ms / 1000)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Batch processing error: {e}")
                await asyncio.sleep(0.1)
    
    async def _process_batch(self):
        """Process a batch of embedding requests"""
        async with self._lock:
            if not self._queue:
                return
            
            # Collect batch, prioritizing interactive requests
            batch: List[BatchTask] = []
            remaining: deque[BatchTask] = deque()
            
            # First pass: collect interactive requests
            while self._queue and len(batch) < self._batch_size:
                task = self._queue.popleft()
                if task.priority == Priority.INTERACTIVE:
                    batch.append(task)
                else:
                    remaining.append(task)
            
            # Second pass: fill with other requests
            while remaining and len(batch) < self._batch_size:
                batch.append(remaining.popleft())
            
            # Put remaining back
            self._queue.extendleft(reversed(remaining))
            
            if not batch:
                return
        
        # Process batch outside lock
        try:
            embedding_service, cache = self._get_services()
            
            # Separate cached and uncached
            texts = [task.data for task in batch]
            cached_results, uncached_texts = cache.get_batch(texts)
            
            # Generate embeddings for uncached
            new_embeddings = {}
            for text in uncached_texts:
                start = time.time()
                embedding = embedding_service.generate_embedding(text)
                latency_ms = (time.time() - start) * 1000
                
                if embedding:
                    new_embeddings[text] = embedding
                    cache.set(text, embedding)
                    self._latencies.append(latency_ms)
            
            # Complete tasks
            for task in batch:
                text = task.data
                if text in cached_results:
                    task.complete(result=cached_results[text])
                elif text in new_embeddings:
                    task.complete(result=new_embeddings[text])
                else:
                    task.complete(error=ValueError(f"Failed to generate embedding for: {text[:50]}..."))
                
                self._stats.completed_tasks += 1
                
                # Call callback if provided
                if task.callback:
                    try:
                        await task.callback(task.result)
                    except Exception as e:
                        logger.warning(f"Task callback failed: {e}")
            
            # Update stats
            self._stats.batches_processed += 1
            if batch:
                self._stats.avg_batch_size = (
                    (self._stats.avg_batch_size * (self._stats.batches_processed - 1) + len(batch))
                    / self._stats.batches_processed
                )
            
            if self._latencies:
                self._stats.avg_latency_ms = sum(self._latencies) / len(self._latencies)
                sorted_latencies = sorted(self._latencies[-1000:])  # Keep last 1000
                self._stats.p95_latency_ms = sorted_latencies[int(len(sorted_latencies) * 0.95)]
            
            logger.debug(f"Processed batch of {len(batch)} embeddings")
            
        except Exception as e:
            logger.error(f"Batch processing failed: {e}")
            for task in batch:
                if not task.completed:
                    task.complete(error=e)
                    self._stats.failed_tasks += 1
    
    async def generate_embedding(
        self,
        text: str,
        priority: Priority = Priority.INTERACTIVE,
        timeout_ms: float = INTERACTIVE_TIMEOUT_MS
    ) -> List[float]:
        """
        Generate embedding with batching and caching.
        
        For interactive requests, checks cache first and returns immediately if found.
        Otherwise, queues request and waits for batch processing.
        
        Args:
            text: Text to embed
            priority: Request priority
            timeout_ms: Maximum wait time
            
        Returns:
            Embedding vector
        """
        if not text or not text.strip():
            return []
        
        # Check cache first for all requests
        _, cache = self._get_services()
        cached = cache.get(text)
        if cached is not None:
            return cached
        
        # For interactive requests with tight timeout, process immediately
        if priority == Priority.INTERACTIVE and timeout_ms <= INTERACTIVE_TIMEOUT_MS:
            embedding_service, _ = self._get_services()
            start = time.time()
            embedding = embedding_service.generate_embedding(text)
            latency_ms = (time.time() - start) * 1000
            
            if embedding:
                cache.set(text, embedding)
                self._latencies.append(latency_ms)
            
            return embedding
        
        # Queue for batch processing
        task = BatchTask(
            id=f"emb_{time.time()}_{hash(text)}",
            priority=priority,
            data=text,
            timeout_ms=timeout_ms
        )
        
        async with self._lock:
            self._queue.append(task)
            self._stats.total_tasks += 1
            self._stats.queue_depth = len(self._queue)
        
        # Wait for completion
        result = await task.wait(timeout=timeout_ms / 1000)
        return result
    
    async def generate_embeddings_batch(
        self,
        texts: List[str],
        priority: Priority = Priority.NORMAL
    ) -> Dict[str, List[float]]:
        """
        Generate embeddings for multiple texts efficiently.
        
        Args:
            texts: List of texts to embed
            priority: Request priority
            
        Returns:
            Dictionary mapping text -> embedding
        """
        _, cache = self._get_services()
        
        # Check cache
        cached_results, uncached_texts = cache.get_batch(texts)
        
        if not uncached_texts:
            return cached_results
        
        # Queue uncached texts
        tasks = []
        async with self._lock:
            for text in uncached_texts:
                task = BatchTask(
                    id=f"emb_{time.time()}_{hash(text)}",
                    priority=priority,
                    data=text,
                    timeout_ms=5000
                )
                self._queue.append(task)
                tasks.append(task)
                self._stats.total_tasks += 1
            self._stats.queue_depth = len(self._queue)
        
        # Wait for all completions
        results = dict(cached_results)
        for task in tasks:
            try:
                embedding = await task.wait()
                if embedding:
                    results[task.data] = embedding
            except Exception as e:
                logger.warning(f"Failed to generate embedding: {e}")
        
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get processor statistics"""
        return self._stats.to_dict()


class BackgroundTaskQueue:
    """
    General-purpose background task queue for non-interactive operations.
    
    Use cases:
    - Document indexing
    - Bulk embedding generation
    - Cache warming
    """
    
    def __init__(self, max_workers: int = 3):
        self._queue: asyncio.Queue = None
        self._workers: List[asyncio.Task] = []
        self._max_workers = max_workers
        self._running = False
        self._stats = {
            "enqueued": 0,
            "completed": 0,
            "failed": 0
        }
    
    async def start(self):
        """Start background workers"""
        if self._running:
            return
        
        self._queue = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
        self._running = True
        
        for i in range(self._max_workers):
            worker = asyncio.create_task(self._worker(f"worker-{i}"))
            self._workers.append(worker)
        
        logger.info(f"Background task queue started with {self._max_workers} workers")
    
    async def stop(self):
        """Stop background workers"""
        self._running = False
        
        for worker in self._workers:
            worker.cancel()
        
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        logger.info("Background task queue stopped")
    
    async def _worker(self, name: str):
        """Worker coroutine"""
        while self._running:
            try:
                task_func, args, kwargs = await asyncio.wait_for(
                    self._queue.get(),
                    timeout=1.0
                )
                
                try:
                    await task_func(*args, **kwargs)
                    self._stats["completed"] += 1
                except Exception as e:
                    logger.error(f"{name} task failed: {e}")
                    self._stats["failed"] += 1
                finally:
                    self._queue.task_done()
                    
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
    
    async def enqueue(
        self,
        func: Callable[..., Awaitable[Any]],
        *args,
        **kwargs
    ) -> bool:
        """
        Enqueue a task for background processing.
        
        Args:
            func: Async function to execute
            *args: Positional arguments
            **kwargs: Keyword arguments
            
        Returns:
            True if enqueued successfully
        """
        if not self._running:
            await self.start()
        
        try:
            self._queue.put_nowait((func, args, kwargs))
            self._stats["enqueued"] += 1
            return True
        except asyncio.QueueFull:
            logger.warning("Background queue full, task dropped")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get queue statistics"""
        return {
            **self._stats,
            "queue_size": self._queue.qsize() if self._queue else 0
        }


# Singleton instances
embedding_batch_processor = EmbeddingBatchProcessor()
background_task_queue = BackgroundTaskQueue()


async def initialize_batch_processors():
    """Initialize all batch processors"""
    await embedding_batch_processor.start()
    await background_task_queue.start()


async def shutdown_batch_processors():
    """Shutdown all batch processors"""
    await embedding_batch_processor.stop()
    await background_task_queue.stop()
