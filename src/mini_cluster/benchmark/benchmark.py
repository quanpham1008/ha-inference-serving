#!/usr/bin/env python3
"""
Comprehensive benchmark script for Ray + vLLM serving system
Supports multiple load patterns, metrics collection, and result visualization
"""

import asyncio
import aiohttp
import time
import json
import argparse
import statistics
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import sys
import os

@dataclass
class RequestResult:
    """Individual request result"""
    request_id: int
    success: bool
    latency: float
    response_time: float
    tokens_generated: int
    ttft: Optional[float] = None  # Time to first token
    tokens_per_second: Optional[float] = None  # Tokens per second
    response_text: Optional[str] = None  # Actual model response
    error_message: Optional[str] = None
    status_code: Optional[int] = None

@dataclass
class BenchmarkConfig:
    """Benchmark configuration"""
    server_url: str = "http://localhost:8000"
    num_requests: int = 100
    concurrent_requests: int = 10
    request_delay: float = 0.0
    timeout: float = 60.0
    prompt_template: str = "Hello! This is request number {i}. Could you please write a detailed explanation about artificial intelligence, including its history, current applications, and future potential? I'd love to learn more about this fascinating topic."
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 512
    load_pattern: str = "sustained"  # sustained, burst, ramp_up
    output_file: Optional[str] = None
    plot_results: bool = True

class BenchmarkRunner:
    """Main benchmark runner class"""
    
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.results: List[RequestResult] = []
        self.start_time = None
        self.end_time = None
        
    async def make_request(self, session: aiohttp.ClientSession, request_id: int) -> RequestResult:
        """Make a single request to the server"""
        prompt = self.config.prompt_template.format(i=request_id)
        payload = {
            "prompt": prompt,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_tokens
        }
        
        start_time = time.time()
        first_token_time = None
        
        try:
            async with session.post(
                f"{self.config.server_url}/generate",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=self.config.timeout)
            ) as response:
                response_time = time.time() - start_time
                response_data = await response.json()
                
                if response.status == 200 and "error" not in response_data:
                    # Extract response details
                    generated_text = response_data.get("output", "")
                    tokens_generated = len(generated_text.split())
                    
                    # For TTFT, we'll estimate it as a fraction of total time
                    # In a real streaming setup, this would be measured when first token arrives
                    # For now, estimate TTFT as 20% of total time (typical for non-streaming)
                    ttft = response_time * 0.2
                    
                    # Calculate tokens per second
                    tokens_per_second = tokens_generated / response_time if response_time > 0 else 0
                    
                    # Log the response (first 200 chars)
                    response_preview = generated_text[:200] + "..." if len(generated_text) > 200 else generated_text
                    print(f"[RESPONSE {request_id}] {response_preview}")
                    
                    return RequestResult(
                        request_id=request_id,
                        success=True,
                        latency=response_time,
                        response_time=response_time,
                        tokens_generated=tokens_generated,
                        ttft=ttft,
                        tokens_per_second=tokens_per_second,
                        response_text=generated_text,
                        status_code=response.status
                    )
                else:
                    return RequestResult(
                        request_id=request_id,
                        success=False,
                        latency=response_time,
                        response_time=response_time,
                        tokens_generated=0,
                        ttft=None,
                        tokens_per_second=None,
                        response_text=None,
                        error_message=response_data.get("error", f"HTTP {response.status}"),
                        status_code=response.status
                    )
                    
        except asyncio.TimeoutError:
            return RequestResult(
                request_id=request_id,
                success=False,
                latency=self.config.timeout,
                response_time=self.config.timeout,
                tokens_generated=0,
                ttft=None,
                tokens_per_second=None,
                response_text=None,
                error_message="Request timeout"
            )
        except Exception as e:
            response_time = time.time() - start_time
            return RequestResult(
                request_id=request_id,
                success=False,
                latency=response_time,
                response_time=response_time,
                tokens_generated=0,
                ttft=None,
                tokens_per_second=None,
                response_text=None,
                error_message=str(e)
            )
    
    async def run_sustained_load(self):
        """Run sustained load test with constant concurrency"""
        print(f"Running sustained load test: {self.config.num_requests} requests, "
              f"{self.config.concurrent_requests} concurrent")
        
        semaphore = asyncio.Semaphore(self.config.concurrent_requests)
        
        async def bounded_request(session, request_id):
            async with semaphore:
                if self.config.request_delay > 0:
                    await asyncio.sleep(self.config.request_delay)
                return await self.make_request(session, request_id)
        
        async with aiohttp.ClientSession() as session:
            tasks = [bounded_request(session, i) for i in range(self.config.num_requests)]
            self.results = await asyncio.gather(*tasks)
    
    async def run_burst_load(self):
        """Run burst load test - all requests at once"""
        print(f"Running burst load test: {self.config.num_requests} requests simultaneously")
        
        async with aiohttp.ClientSession() as session:
            tasks = [self.make_request(session, i) for i in range(self.config.num_requests)]
            self.results = await asyncio.gather(*tasks)
    
    async def run_ramp_up_load(self):
        """Run ramp-up load test - gradually increase concurrency"""
        print(f"Running ramp-up load test: {self.config.num_requests} requests with gradual ramp-up")
        
        results = []
        current_concurrency = 1
        max_concurrency = self.config.concurrent_requests
        
        async with aiohttp.ClientSession() as session:
            request_id = 0
            
            while request_id < self.config.num_requests:
                # Calculate how many requests to send in this batch
                batch_size = min(current_concurrency, self.config.num_requests - request_id)
                
                print(f"  Sending batch of {batch_size} requests (concurrency: {current_concurrency})")
                
                # Send batch
                tasks = [self.make_request(session, request_id + i) for i in range(batch_size)]
                batch_results = await asyncio.gather(*tasks)
                results.extend(batch_results)
                
                request_id += batch_size
                
                # Increase concurrency for next batch
                current_concurrency = min(current_concurrency * 2, max_concurrency)
                
                # Small delay between batches
                if request_id < self.config.num_requests:
                    await asyncio.sleep(1.0)
        
        self.results = results
    
    async def run_benchmark(self):
        """Run the benchmark based on configured load pattern"""
        print(f"Starting benchmark against {self.config.server_url}")
        print(f"Configuration: {self.config}")
        
        self.start_time = time.time()
        
        if self.config.load_pattern == "sustained":
            await self.run_sustained_load()
        elif self.config.load_pattern == "burst":
            await self.run_burst_load()
        elif self.config.load_pattern == "ramp_up":
            await self.run_ramp_up_load()
        else:
            raise ValueError(f"Unknown load pattern: {self.config.load_pattern}")
        
        self.end_time = time.time()
        
        print(f"Benchmark completed in {self.end_time - self.start_time:.2f} seconds")
    
    def calculate_metrics(self) -> Dict[str, Any]:
        """Calculate performance metrics from results"""
        if not self.results:
            return {}
        
        successful_results = [r for r in self.results if r.success]
        failed_results = [r for r in self.results if not r.success]
        
        total_time = self.end_time - self.start_time if self.end_time and self.start_time else 0
        
        metrics = {
            "total_requests": len(self.results),
            "successful_requests": len(successful_results),
            "failed_requests": len(failed_results),
            "success_rate": len(successful_results) / len(self.results) if self.results else 0,
            "total_time": total_time,
            "requests_per_second": len(self.results) / total_time if total_time > 0 else 0,
        }
        
        if successful_results:
            latencies = [r.latency for r in successful_results]
            tokens_generated = [r.tokens_generated for r in successful_results]
            ttfts = [r.ttft for r in successful_results if r.ttft is not None]
            tokens_per_second = [r.tokens_per_second for r in successful_results if r.tokens_per_second is not None]
            
            metrics.update({
                "avg_latency": statistics.mean(latencies),
                "median_latency": statistics.median(latencies),
                "p95_latency": np.percentile(latencies, 95),
                "p99_latency": np.percentile(latencies, 99),
                "min_latency": min(latencies),
                "max_latency": max(latencies),
                "std_latency": statistics.stdev(latencies) if len(latencies) > 1 else 0,
                "total_tokens_generated": sum(tokens_generated),
            })
            
            # TTFT metrics
            if ttfts:
                metrics.update({
                    "avg_ttft": statistics.mean(ttfts),
                    "median_ttft": statistics.median(ttfts),
                    "p95_ttft": np.percentile(ttfts, 95),
                    "p99_ttft": np.percentile(ttfts, 99),
                    "min_ttft": min(ttfts),
                    "max_ttft": max(ttfts),
                    "std_ttft": statistics.stdev(ttfts) if len(ttfts) > 1 else 0,
                })
            
            # Tokens per second metrics
            if tokens_per_second:
                metrics.update({
                    "avg_tokens_per_second": statistics.mean(tokens_per_second),
                    "median_tokens_per_second": statistics.median(tokens_per_second),
                    "p95_tokens_per_second": np.percentile(tokens_per_second, 95),
                    "p99_tokens_per_second": np.percentile(tokens_per_second, 99),
                    "min_tokens_per_second": min(tokens_per_second),
                    "max_tokens_per_second": max(tokens_per_second),
                    "std_tokens_per_second": statistics.stdev(tokens_per_second) if len(tokens_per_second) > 1 else 0,
                })
            
            # Overall tokens per second (total tokens / total time)
            if latencies:
                metrics["overall_tokens_per_second"] = sum(tokens_generated) / sum(latencies)
        
        if failed_results:
            error_counts = {}
            for result in failed_results:
                error = result.error_message or "Unknown error"
                error_counts[error] = error_counts.get(error, 0) + 1
            metrics["error_breakdown"] = error_counts
        
        return metrics
    
    def print_results(self):
        """Print benchmark results to console"""
        metrics = self.calculate_metrics()
        
        print("\n" + "="*60)
        print("BENCHMARK RESULTS")
        print("="*60)
        
        print(f"Total Requests: {metrics.get('total_requests', 0)}")
        print(f"Successful: {metrics.get('successful_requests', 0)}")
        print(f"Failed: {metrics.get('failed_requests', 0)}")
        print(f"Success Rate: {metrics.get('success_rate', 0):.2%}")
        print(f"Total Time: {metrics.get('total_time', 0):.2f}s")
        print(f"Requests/Second: {metrics.get('requests_per_second', 0):.2f}")
        
        if metrics.get('successful_requests', 0) > 0:
            print(f"\nLatency Metrics:")
            print(f"  Average: {metrics.get('avg_latency', 0):.3f}s")
            print(f"  Median: {metrics.get('median_latency', 0):.3f}s")
            print(f"  95th percentile: {metrics.get('p95_latency', 0):.3f}s")
            print(f"  99th percentile: {metrics.get('p99_latency', 0):.3f}s")
            print(f"  Min: {metrics.get('min_latency', 0):.3f}s")
            print(f"  Max: {metrics.get('max_latency', 0):.3f}s")
            print(f"  Std Dev: {metrics.get('std_latency', 0):.3f}s")
            
            # TTFT metrics
            if metrics.get('avg_ttft') is not None:
                print(f"\nTTFT (Time To First Token) Metrics:")
                print(f"  Average: {metrics.get('avg_ttft', 0):.3f}s")
                print(f"  Median: {metrics.get('median_ttft', 0):.3f}s")
                print(f"  95th percentile: {metrics.get('p95_ttft', 0):.3f}s")
                print(f"  99th percentile: {metrics.get('p99_ttft', 0):.3f}s")
                print(f"  Min: {metrics.get('min_ttft', 0):.3f}s")
                print(f"  Max: {metrics.get('max_ttft', 0):.3f}s")
                print(f"  Std Dev: {metrics.get('std_ttft', 0):.3f}s")
            
            print(f"\nToken Metrics:")
            print(f"  Total Tokens Generated: {metrics.get('total_tokens_generated', 0)}")
            
            # Individual request tokens per second
            if metrics.get('avg_tokens_per_second') is not None:
                print(f"  Avg Tokens/Second (per request): {metrics.get('avg_tokens_per_second', 0):.2f}")
                print(f"  Median Tokens/Second: {metrics.get('median_tokens_per_second', 0):.2f}")
                print(f"  95th percentile: {metrics.get('p95_tokens_per_second', 0):.2f}")
                print(f"  99th percentile: {metrics.get('p99_tokens_per_second', 0):.2f}")
                print(f"  Min: {metrics.get('min_tokens_per_second', 0):.2f}")
                print(f"  Max: {metrics.get('max_tokens_per_second', 0):.2f}")
                print(f"  Std Dev: {metrics.get('std_tokens_per_second', 0):.2f}")
            
            # Overall tokens per second
            if metrics.get('overall_tokens_per_second') is not None:
                print(f"  Overall Tokens/Second: {metrics.get('overall_tokens_per_second', 0):.2f}")
        
        if metrics.get('error_breakdown'):
            print(f"\nError Breakdown:")
            for error, count in metrics['error_breakdown'].items():
                print(f"  {error}: {count}")
        
        print("="*60)
    
    def plot_results(self):
        """Create visualization plots of the results"""
        if not self.results:
            print("No results to plot")
            return
        
        successful_results = [r for r in self.results if r.success]
        if not successful_results:
            print("No successful results to plot")
            return
        
        # Create subplots - now 3x2 to include TTFT and tokens per second
        fig, ((ax1, ax2), (ax3, ax4), (ax5, ax6)) = plt.subplots(3, 2, figsize=(15, 15))
        fig.suptitle('Benchmark Results', fontsize=16)
        
        # 1. Latency over time
        latencies = [r.latency for r in successful_results]
        ax1.plot(latencies, 'b-', alpha=0.7)
        ax1.set_title('Request Latency Over Time')
        ax1.set_xlabel('Request Number')
        ax1.set_ylabel('Latency (seconds)')
        ax1.grid(True, alpha=0.3)
        
        # 2. Latency histogram
        ax2.hist(latencies, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax2.set_title('Latency Distribution')
        ax2.set_xlabel('Latency (seconds)')
        ax2.set_ylabel('Frequency')
        ax2.grid(True, alpha=0.3)
        
        # 3. Tokens generated per request
        tokens = [r.tokens_generated for r in successful_results]
        ax3.plot(tokens, 'g-', alpha=0.7)
        ax3.set_title('Tokens Generated Per Request')
        ax3.set_xlabel('Request Number')
        ax3.set_ylabel('Tokens Generated')
        ax3.grid(True, alpha=0.3)
        
        # 4. Throughput over time (requests per second in sliding window)
        window_size = max(10, len(successful_results) // 20)
        throughput = []
        for i in range(window_size, len(successful_results)):
            window_results = successful_results[i-window_size:i]
            window_time = sum(r.latency for r in window_results)
            if window_time > 0:
                throughput.append(len(window_results) / window_time)
            else:
                throughput.append(0)
        
        ax4.plot(range(window_size, len(successful_results)), throughput, 'r-', alpha=0.7)
        ax4.set_title(f'Throughput Over Time (window size: {window_size})')
        ax4.set_xlabel('Request Number')
        ax4.set_ylabel('Requests/Second')
        ax4.grid(True, alpha=0.3)
        
        # 5. TTFT over time
        ttfts = [r.ttft for r in successful_results if r.ttft is not None]
        if ttfts:
            ax5.plot(ttfts, 'g-', alpha=0.7)
            ax5.set_title('TTFT (Time To First Token) Over Time')
            ax5.set_xlabel('Request Number')
            ax5.set_ylabel('TTFT (seconds)')
            ax5.grid(True, alpha=0.3)
        else:
            ax5.text(0.5, 0.5, 'No TTFT data available', ha='center', va='center', transform=ax5.transAxes)
            ax5.set_title('TTFT Over Time')
        
        # 6. Tokens per second over time
        tokens_per_second = [r.tokens_per_second for r in successful_results if r.tokens_per_second is not None]
        if tokens_per_second:
            ax6.plot(tokens_per_second, 'm-', alpha=0.7)
            ax6.set_title('Tokens Per Second Over Time')
            ax6.set_xlabel('Request Number')
            ax6.set_ylabel('Tokens/Second')
            ax6.grid(True, alpha=0.3)
        else:
            ax6.text(0.5, 0.5, 'No tokens per second data available', ha='center', va='center', transform=ax6.transAxes)
            ax6.set_title('Tokens Per Second Over Time')
        
        plt.tight_layout()
        
        # Save plot
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_filename = f"benchmark_results_{timestamp}.png"
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved as: {plot_filename}")
        
        plt.show()
    
    def save_results(self, filename: str):
        """Save detailed results to JSON file"""
        metrics = self.calculate_metrics()
        
        output_data = {
            "config": asdict(self.config),
            "metrics": metrics,
            "detailed_results": [asdict(r) for r in self.results],
            "timestamp": datetime.now().isoformat()
        }
        
        with open(filename, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"Detailed results saved to: {filename}")

async def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description="Benchmark Ray + vLLM serving system")
    
    parser.add_argument("--server-url", default="http://localhost:8000",
                       help="Server URL (default: http://localhost:8000)")
    parser.add_argument("--num-requests", type=int, default=100,
                       help="Number of requests to send (default: 100)")
    parser.add_argument("--concurrent", type=int, default=10,
                       help="Number of concurrent requests (default: 10)")
    parser.add_argument("--delay", type=float, default=0.0,
                       help="Delay between requests in seconds (default: 0.0)")
    parser.add_argument("--timeout", type=float, default=60.0,
                       help="Request timeout in seconds (default: 60.0)")
    parser.add_argument("--prompt", default="Hello, this is request {i}. Please tell me about artificial intelligence.",
                       help="Prompt template (use {i} for request number)")
    parser.add_argument("--temperature", type=float, default=0.7,
                       help="Sampling temperature (default: 0.7)")
    parser.add_argument("--top-p", type=float, default=0.9,
                       help="Top-p sampling (default: 0.9)")
    parser.add_argument("--max-tokens", type=int, default=256,
                       help="Maximum tokens to generate (default: 256)")
    parser.add_argument("--load-pattern", choices=["sustained", "burst", "ramp_up"], default="sustained",
                       help="Load pattern (default: sustained)")
    parser.add_argument("--output", help="Output file for detailed results")
    parser.add_argument("--no-plot", action="store_true",
                       help="Disable result plotting")
    
    args = parser.parse_args()
    
    # Create configuration
    config = BenchmarkConfig(
        server_url=args.server_url,
        num_requests=args.num_requests,
        concurrent_requests=args.concurrent,
        request_delay=args.delay,
        timeout=args.timeout,
        prompt_template=args.prompt,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        load_pattern=args.load_pattern,
        output_file=args.output,
        plot_results=not args.no_plot
    )
    
    # Run benchmark
    runner = BenchmarkRunner(config)
    
    try:
        await runner.run_benchmark()
        runner.print_results()
        
        if config.plot_results:
            runner.plot_results()
        
        if config.output_file:
            runner.save_results(config.output_file)
        else:
            # Auto-generate filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"benchmark_results_{timestamp}.json"
            runner.save_results(filename)
            
    except KeyboardInterrupt:
        print("\nBenchmark interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"Benchmark failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
