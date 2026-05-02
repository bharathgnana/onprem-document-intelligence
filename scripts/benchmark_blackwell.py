#!/usr/bin/env python3
"""
Blackwell GPU Optimization Benchmark Suite

Comprehensive benchmarks for:
1. LLM Inference (Ollama vs TRT-LLM)
2. OCR Processing (Tesseract vs LLM OCR)
3. OCR Decision Engine (CPU vs GPU)
4. End-to-End Document Processing

Usage:
    python benchmark_blackwell.py --all
    python benchmark_blackwell.py --inference
    python benchmark_blackwell.py --ocr
    python benchmark_blackwell.py --decision-engine
"""

import argparse
import asyncio
import base64
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx

# Try GPU imports
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True
except:
    NVML_AVAILABLE = False


@dataclass
class BenchmarkResult:
    """Result from a benchmark run"""
    name: str
    total_requests: int
    total_time_sec: float
    avg_latency_sec: float
    p50_latency_sec: float
    p95_latency_sec: float
    p99_latency_sec: float
    throughput: float
    tokens_per_sec: Optional[float] = None
    gpu_memory_mb: Optional[float] = None
    gpu_utilization: Optional[float] = None
    
    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "total_requests": self.total_requests,
            "total_time_sec": round(self.total_time_sec, 3),
            "avg_latency_sec": round(self.avg_latency_sec, 3),
            "p50_latency_sec": round(self.p50_latency_sec, 3),
            "p95_latency_sec": round(self.p95_latency_sec, 3),
            "p99_latency_sec": round(self.p99_latency_sec, 3),
            "throughput": round(self.throughput, 2),
            "tokens_per_sec": round(self.tokens_per_sec, 1) if self.tokens_per_sec else None,
            "gpu_memory_mb": round(self.gpu_memory_mb, 1) if self.gpu_memory_mb else None,
            "gpu_utilization": round(self.gpu_utilization, 1) if self.gpu_utilization else None,
        }
    
    def print_summary(self):
        print(f"\n{'='*60}")
        print(f"BENCHMARK: {self.name}")
        print(f"{'='*60}")
        print(f"Total Requests:   {self.total_requests}")
        print(f"Total Time:       {self.total_time_sec:.2f}s")
        print(f"Avg Latency:      {self.avg_latency_sec:.3f}s")
        print(f"P50 Latency:      {self.p50_latency_sec:.3f}s")
        print(f"P95 Latency:      {self.p95_latency_sec:.3f}s")
        print(f"P99 Latency:      {self.p99_latency_sec:.3f}s")
        print(f"Throughput:       {self.throughput:.2f} req/s")
        if self.tokens_per_sec:
            print(f"Tokens/sec:       {self.tokens_per_sec:.1f}")
        if self.gpu_memory_mb:
            print(f"GPU Memory:       {self.gpu_memory_mb:.1f} MB")
        if self.gpu_utilization:
            print(f"GPU Utilization:  {self.gpu_utilization:.1f}%")


def get_gpu_stats() -> Tuple[Optional[float], Optional[float]]:
    """Get current GPU memory and utilization"""
    if not NVML_AVAILABLE:
        return None, None
    
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        return mem_info.used / (1024 * 1024), util.gpu
    except:
        return None, None


def calculate_percentile(data: List[float], percentile: float) -> float:
    """Calculate percentile from list of values"""
    sorted_data = sorted(data)
    index = int(len(sorted_data) * percentile / 100)
    return sorted_data[min(index, len(sorted_data) - 1)]


class InferenceBenchmark:
    """Benchmark LLM inference performance"""
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 11434,
        model: str = "qwen3-coder:30b"
    ):
        self.base_url = f"http://{host}:{port}"
        self.model = model
        
        self.prompts = [
            "Summarize the key points of document classification in 3 sentences.",
            "Explain the importance of OCR in modern enterprise document processing.",
            "What are the main components of a Retrieval Augmented Generation system?",
            "Describe the process of intelligent document analysis.",
            "How does hybrid search combine vector and keyword search?",
            "What are the security considerations for on-premise document processing?",
            "Explain the role of embedding models in semantic search.",
            "How do vision models improve OCR accuracy compared to traditional methods?",
        ]
    
    async def run_single_request(
        self,
        client: httpx.AsyncClient,
        prompt: str,
        max_tokens: int = 100
    ) -> Tuple[float, int]:
        """Run a single inference request"""
        start = time.perf_counter()
        
        response = await client.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": max_tokens}
            }
        )
        
        elapsed = time.perf_counter() - start
        data = response.json()
        text = data.get("response", "")
        tokens = len(text.split())
        
        return elapsed, tokens
    
    async def run_benchmark(
        self,
        num_requests: int = 20,
        max_tokens: int = 100,
        concurrent: int = 1
    ) -> BenchmarkResult:
        """Run inference benchmark"""
        print(f"\nRunning inference benchmark: {num_requests} requests, {concurrent} concurrent")
        
        latencies = []
        total_tokens = 0
        
        gpu_mem_samples = []
        gpu_util_samples = []
        
        async with httpx.AsyncClient(timeout=300.0) as client:
            # Warm up
            print("Warming up...")
            await self.run_single_request(client, "Hello", 10)
            
            start_time = time.perf_counter()
            
            for batch_start in range(0, num_requests, concurrent):
                batch_size = min(concurrent, num_requests - batch_start)
                tasks = []
                
                for i in range(batch_size):
                    prompt = self.prompts[(batch_start + i) % len(self.prompts)]
                    tasks.append(self.run_single_request(client, prompt, max_tokens))
                
                results = await asyncio.gather(*tasks)
                
                for elapsed, tokens in results:
                    latencies.append(elapsed)
                    total_tokens += tokens
                
                # Sample GPU stats
                mem, util = get_gpu_stats()
                if mem:
                    gpu_mem_samples.append(mem)
                if util:
                    gpu_util_samples.append(util)
                
                progress = (batch_start + batch_size) / num_requests * 100
                print(f"  Progress: {progress:.0f}% ({batch_start + batch_size}/{num_requests})")
            
            total_time = time.perf_counter() - start_time
        
        return BenchmarkResult(
            name=f"Inference ({self.model})",
            total_requests=num_requests,
            total_time_sec=total_time,
            avg_latency_sec=statistics.mean(latencies),
            p50_latency_sec=statistics.median(latencies),
            p95_latency_sec=calculate_percentile(latencies, 95),
            p99_latency_sec=calculate_percentile(latencies, 99),
            throughput=num_requests / total_time,
            tokens_per_sec=total_tokens / total_time if total_time > 0 else 0,
            gpu_memory_mb=statistics.mean(gpu_mem_samples) if gpu_mem_samples else None,
            gpu_utilization=statistics.mean(gpu_util_samples) if gpu_util_samples else None,
        )


class OCRBenchmark:
    """Benchmark OCR processing performance"""
    
    def __init__(
        self,
        backend_url: str = "http://localhost:8001",
        sample_dir: str = "/app/uploads"
    ):
        self.backend_url = backend_url
        self.sample_dir = Path(sample_dir)
    
    async def run_tesseract_ocr(
        self,
        image_path: str
    ) -> Tuple[float, int]:
        """Run Tesseract OCR on an image"""
        # Import here to avoid circular imports
        sys.path.insert(0, '/app')
        from app.ocr_tesseract import tesseract_ocr_service
        
        start = time.perf_counter()
        text, conf, lang = await tesseract_ocr_service.extract_text_async(image_path)
        elapsed = time.perf_counter() - start
        
        return elapsed, len(text)
    
    async def run_llm_ocr(
        self,
        image_path: str
    ) -> Tuple[float, int]:
        """Run LLM OCR on an image"""
        sys.path.insert(0, '/app')
        from app.ocr_service_local import local_ocr_service
        
        start = time.perf_counter()
        text, conf, lang = await local_ocr_service.extract_text_async(image_path)
        elapsed = time.perf_counter() - start
        
        return elapsed, len(text)
    
    async def run_benchmark(
        self,
        num_pages: int = 10,
        method: str = "both"  # "tesseract", "llm", or "both"
    ) -> List[BenchmarkResult]:
        """Run OCR benchmark"""
        results = []
        
        # Find sample images
        image_files = list(self.sample_dir.glob("*.png")) + \
                     list(self.sample_dir.glob("*.jpg"))
        
        if not image_files:
            print("No sample images found, creating synthetic test...")
            # Create a simple test image
            from PIL import Image, ImageDraw
            test_img = Image.new('RGB', (800, 600), color='white')
            draw = ImageDraw.Draw(test_img)
            draw.text((100, 100), "Test Document\nLine 2\nLine 3", fill='black')
            test_path = "/tmp/test_ocr.png"
            test_img.save(test_path)
            image_files = [Path(test_path)]
        
        # Limit to num_pages
        image_files = image_files[:num_pages] * (num_pages // len(image_files) + 1)
        image_files = image_files[:num_pages]
        
        if method in ["tesseract", "both"]:
            print(f"\nBenchmarking Tesseract OCR on {num_pages} pages...")
            latencies = []
            chars_extracted = []
            
            start_time = time.perf_counter()
            for i, img_path in enumerate(image_files):
                elapsed, chars = await self.run_tesseract_ocr(str(img_path))
                latencies.append(elapsed)
                chars_extracted.append(chars)
                print(f"  Page {i+1}: {elapsed:.2f}s, {chars} chars")
            total_time = time.perf_counter() - start_time
            
            results.append(BenchmarkResult(
                name="Tesseract OCR",
                total_requests=num_pages,
                total_time_sec=total_time,
                avg_latency_sec=statistics.mean(latencies),
                p50_latency_sec=statistics.median(latencies),
                p95_latency_sec=calculate_percentile(latencies, 95),
                p99_latency_sec=calculate_percentile(latencies, 99),
                throughput=num_pages / total_time,
            ))
        
        if method in ["llm", "both"]:
            print(f"\nBenchmarking LLM OCR on {num_pages} pages...")
            latencies = []
            chars_extracted = []
            
            start_time = time.perf_counter()
            for i, img_path in enumerate(image_files):
                elapsed, chars = await self.run_llm_ocr(str(img_path))
                latencies.append(elapsed)
                chars_extracted.append(chars)
                print(f"  Page {i+1}: {elapsed:.2f}s, {chars} chars")
            total_time = time.perf_counter() - start_time
            
            mem, util = get_gpu_stats()
            
            results.append(BenchmarkResult(
                name="LLM OCR (Vision Model)",
                total_requests=num_pages,
                total_time_sec=total_time,
                avg_latency_sec=statistics.mean(latencies),
                p50_latency_sec=statistics.median(latencies),
                p95_latency_sec=calculate_percentile(latencies, 95),
                p99_latency_sec=calculate_percentile(latencies, 99),
                throughput=num_pages / total_time,
                gpu_memory_mb=mem,
                gpu_utilization=util,
            ))
        
        return results


class DecisionEngineBenchmark:
    """Benchmark OCR Decision Engine performance"""
    
    def __init__(self):
        self.gpu_engine = None
        self.cpu_engine = None
    
    def setup(self):
        """Initialize engines"""
        sys.path.insert(0, '/app')
        
        try:
            from app.ocr_decision_engine_gpu import ocr_decision_engine_gpu
            self.gpu_engine = ocr_decision_engine_gpu
        except ImportError:
            print("GPU OCR Decision Engine not available")
        
        try:
            from app.ocr_decision_engine import ocr_decision_engine
            self.cpu_engine = ocr_decision_engine
        except ImportError:
            print("CPU OCR Decision Engine not available")
    
    def benchmark_similarity(
        self,
        num_pairs: int = 100
    ) -> Tuple[BenchmarkResult, BenchmarkResult]:
        """Benchmark similarity calculation CPU vs GPU"""
        # Generate test text pairs
        import random
        import string
        
        def random_text(length: int) -> str:
            words = []
            for _ in range(length):
                word_len = random.randint(3, 10)
                words.append(''.join(random.choices(string.ascii_lowercase, k=word_len)))
            return ' '.join(words)
        
        pairs = [(random_text(100), random_text(100)) for _ in range(num_pairs)]
        
        # CPU benchmark
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        
        vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
        
        print(f"\nBenchmarking similarity calculation ({num_pairs} pairs)...")
        
        # CPU timing
        cpu_start = time.perf_counter()
        cpu_results = []
        for t1, t2 in pairs:
            tfidf = vectorizer.fit_transform([t1, t2])
            sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
            cpu_results.append(sim)
        cpu_time = time.perf_counter() - cpu_start
        
        cpu_result = BenchmarkResult(
            name="Similarity (CPU)",
            total_requests=num_pairs,
            total_time_sec=cpu_time,
            avg_latency_sec=cpu_time / num_pairs,
            p50_latency_sec=cpu_time / num_pairs,
            p95_latency_sec=cpu_time / num_pairs,
            p99_latency_sec=cpu_time / num_pairs,
            throughput=num_pairs / cpu_time,
        )
        
        # GPU timing (if available)
        gpu_result = None
        if GPU_AVAILABLE and self.gpu_engine:
            gpu_start = time.perf_counter()
            gpu_results, gpu_used = self.gpu_engine.similarity_calculator.calculate_batch_similarity_gpu(pairs)
            gpu_time = time.perf_counter() - gpu_start
            
            mem, util = get_gpu_stats()
            
            gpu_result = BenchmarkResult(
                name=f"Similarity (GPU: {gpu_used})",
                total_requests=num_pairs,
                total_time_sec=gpu_time,
                avg_latency_sec=gpu_time / num_pairs,
                p50_latency_sec=gpu_time / num_pairs,
                p95_latency_sec=gpu_time / num_pairs,
                p99_latency_sec=gpu_time / num_pairs,
                throughput=num_pairs / gpu_time,
                gpu_memory_mb=mem,
                gpu_utilization=util,
            )
        
        return cpu_result, gpu_result


def print_comparison(results: List[BenchmarkResult], baseline_name: str):
    """Print comparison table"""
    baseline = next((r for r in results if baseline_name in r.name), results[0])
    
    print(f"\n{'='*70}")
    print("COMPARISON SUMMARY")
    print(f"{'='*70}")
    print(f"{'Benchmark':<25} {'Throughput':>12} {'Speedup':>10} {'P50 Latency':>12}")
    print(f"{'-'*70}")
    
    for result in results:
        speedup = result.throughput / baseline.throughput if baseline.throughput > 0 else 1.0
        print(f"{result.name:<25} {result.throughput:>10.2f}/s {speedup:>9.1f}x {result.p50_latency_sec:>10.3f}s")


async def main():
    parser = argparse.ArgumentParser(description="Blackwell GPU Optimization Benchmark")
    parser.add_argument("--all", action="store_true", help="Run all benchmarks")
    parser.add_argument("--inference", action="store_true", help="Run inference benchmark")
    parser.add_argument("--ocr", action="store_true", help="Run OCR benchmark")
    parser.add_argument("--decision-engine", action="store_true", help="Run decision engine benchmark")
    parser.add_argument("--num-requests", type=int, default=20, help="Number of requests")
    parser.add_argument("--concurrent", type=int, default=1, help="Concurrent requests")
    parser.add_argument("--model", type=str, default="qwen3-coder:30b", help="Model to benchmark")
    parser.add_argument("--output", type=str, help="Output JSON file for results")
    
    args = parser.parse_args()
    
    if not any([args.all, args.inference, args.ocr, args.decision_engine]):
        args.all = True
    
    all_results = []
    
    print("="*60)
    print("BLACKWELL GPU OPTIMIZATION BENCHMARK")
    print("="*60)
    print(f"GPU Available: {GPU_AVAILABLE}")
    print(f"NVML Available: {NVML_AVAILABLE}")
    
    if NVML_AVAILABLE:
        mem, util = get_gpu_stats()
        print(f"Current GPU Memory: {mem:.1f} MB" if mem else "")
        print(f"Current GPU Util: {util:.1f}%" if util else "")
    
    if args.all or args.inference:
        benchmark = InferenceBenchmark(model=args.model)
        result = await benchmark.run_benchmark(
            num_requests=args.num_requests,
            concurrent=args.concurrent
        )
        result.print_summary()
        all_results.append(result)
    
    if args.all or args.ocr:
        benchmark = OCRBenchmark()
        results = await benchmark.run_benchmark(num_pages=min(args.num_requests, 10))
        for result in results:
            result.print_summary()
            all_results.append(result)
    
    if args.all or args.decision_engine:
        benchmark = DecisionEngineBenchmark()
        benchmark.setup()
        cpu_result, gpu_result = benchmark.benchmark_similarity(num_pairs=100)
        
        if cpu_result:
            cpu_result.print_summary()
            all_results.append(cpu_result)
        if gpu_result:
            gpu_result.print_summary()
            all_results.append(gpu_result)
        
        if cpu_result and gpu_result:
            speedup = gpu_result.throughput / cpu_result.throughput
            print(f"\n🚀 GPU Speedup: {speedup:.1f}x")
    
    # Print comparison
    if len(all_results) > 1:
        print_comparison(all_results, "CPU")
    
    # Save results
    if args.output:
        with open(args.output, 'w') as f:
            json.dump([r.to_dict() for r in all_results], f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
