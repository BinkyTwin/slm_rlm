"""Main experiment runner for RLM + SLM benchmarks."""

import json
import time
import argparse
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import Optional, List, Any

from openai import OpenAI

from config import (
    SLM_MODELS,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    RESULTS_DIR,
    LOGS_DIR,
    EXPERIMENT_CONFIG,
    RLM_CONFIG,
    DEFAULT_MODEL,
)
from rate_limiter import get_rate_limiter, RateLimitExceeded


@dataclass
class ExperimentResult:
    """Result of a single experiment (baseline or RLM)."""
    
    model_name: str
    benchmark_name: str
    mode: str  # "baseline" or "rlm"
    
    # Success metrics
    success: bool = False
    error_message: Optional[str] = None
    
    # Performance metrics
    total_time_seconds: float = 0.0
    num_llm_calls: int = 0
    num_recursive_calls: int = 0
    total_tokens_input: int = 0
    total_tokens_output: int = 0
    
    # Quality metrics
    score: float = 0.0
    raw_output: str = ""
    
    # Metadata
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    context_size: int = 0


class SLMExperimentRunner:
    """
    Runs RLM experiments comparing baseline vs RLM on SLMs.
    
    For each model and benchmark:
    1. Run baseline (direct LLM call)
    2. Run RLM (with recursion)
    3. Compare and save results
    """
    
    def __init__(
        self,
        output_dir: Optional[Path] = None,
        use_rate_limiter: bool = True,
        verbose: bool = True,
    ):
        self.output_dir = output_dir or RESULTS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.verbose = verbose
        self.results: List[ExperimentResult] = []
        
        # Rate limiter
        self.rate_limiter = get_rate_limiter() if use_rate_limiter else None
        
        # OpenAI client for baseline calls
        self.client = OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=OPENROUTER_API_KEY,
        )
        
        # RLM logger (lazy import)
        self.rlm_logger = None
        
    def _log(self, message: str):
        """Print message if verbose mode is on."""
        if self.verbose:
            print(message)
    
    def _wait_for_rate_limit(self):
        """Wait if needed to respect rate limits."""
        if self.rate_limiter:
            try:
                self.rate_limiter.wait_if_needed()
            except RateLimitExceeded as e:
                self._log(f"❌ {e}")
                raise
    
    def run_baseline(
        self,
        model_key: str,
        prompt: str,
        benchmark_name: str,
    ) -> ExperimentResult:
        """Run a benchmark without RLM (direct API call)."""
        
        self._wait_for_rate_limit()
        
        model_config = SLM_MODELS[model_key]
        start_time = time.time()
        
        result = ExperimentResult(
            model_name=model_key,
            benchmark_name=benchmark_name,
            mode="baseline",
        )
        
        try:
            response = self.client.chat.completions.create(
                model=model_config["model_id"],
                messages=[{"role": "user", "content": prompt}],
                timeout=RLM_CONFIG.get("timeout_seconds", 300),
            )
            
            result.success = True
            result.raw_output = response.choices[0].message.content or ""
            result.num_llm_calls = 1
            result.total_tokens_input = response.usage.prompt_tokens if response.usage else 0
            result.total_tokens_output = response.usage.completion_tokens if response.usage else 0
            
        except Exception as e:
            result.error_message = str(e)
            self._log(f"    ⚠️ Error: {e}")
        
        result.total_time_seconds = time.time() - start_time
        return result
    
    def run_rlm(
        self,
        model_key: str,
        prompt: str,
        benchmark_name: str,
    ) -> ExperimentResult:
        """Run a benchmark with RLM (recursive calls)."""
        
        self._wait_for_rate_limit()
        
        model_config = SLM_MODELS[model_key]
        start_time = time.time()
        
        result = ExperimentResult(
            model_name=model_key,
            benchmark_name=benchmark_name,
            mode="rlm",
        )
        
        try:
            # Lazy import RLM (may not be installed locally)
            from rlm import RLM
            from rlm.logger import RLMLogger
            
            # Setup logger for trajectory visualization
            if self.rlm_logger is None:
                self.rlm_logger = RLMLogger(log_dir=str(LOGS_DIR))
            
            # Create RLM instance
            rlm = RLM(
                backend="openrouter",
                backend_kwargs={
                    "model_name": model_config["model_id"],
                    "api_key": OPENROUTER_API_KEY,
                },
                environment=RLM_CONFIG.get("environment", "local"),
                verbose=self.verbose,
                logger=self.rlm_logger,
            )
            
            # Run RLM completion
            completion = rlm.completion(prompt)
            
            result.success = True
            result.raw_output = completion.response or ""
            # TODO: Extract metrics from logger
            # result.num_recursive_calls = ...
            
        except ImportError:
            result.error_message = "RLM not installed. Run inside Docker container."
            self._log("    ⚠️ RLM not installed. Use Docker environment.")
            
        except Exception as e:
            result.error_message = str(e)
            self._log(f"    ⚠️ Error: {e}")
        
        result.total_time_seconds = time.time() - start_time
        return result
    
    def run_experiment(
        self,
        models: Optional[List[str]] = None,
        benchmarks: Optional[List[dict]] = None,
        modes: Optional[List[str]] = None,
    ) -> List[ExperimentResult]:
        """
        Run experiments for specified models and benchmarks.
        
        Args:
            models: List of model keys to test (default: all)
            benchmarks: List of benchmark dicts with 'name' and 'prompt'
            modes: List of modes to run ("baseline", "rlm", or both)
        
        Returns:
            List of ExperimentResult objects
        """
        models = models or list(SLM_MODELS.keys())
        modes = modes or ["baseline", "rlm"]
        
        if not benchmarks:
            self._log("⚠️ No benchmarks provided. Using sample benchmark.")
            benchmarks = [{
                "name": "sample_test",
                "prompt": "Calculate the sum of the first 10 prime numbers and explain your reasoning.",
            }]
        
        total_tests = len(models) * len(benchmarks) * len(modes)
        current_test = 0
        
        self._log(f"🚀 Starting experiments: {len(models)} models × {len(benchmarks)} benchmarks × {len(modes)} modes = {total_tests} tests")
        self._log("")
        
        for model_key in models:
            model_config = SLM_MODELS[model_key]
            self._log(f"{'='*60}")
            self._log(f"🤖 Model: {model_config['description']}")
            self._log(f"{'='*60}")
            
            for benchmark in benchmarks:
                self._log(f"\n📊 Benchmark: {benchmark['name']}")
                prompt = benchmark.get("prompt") or benchmark.get("question", "")
                
                for mode in modes:
                    current_test += 1
                    self._log(f"  [{current_test}/{total_tests}] Running {mode}...", )
                    
                    if mode == "baseline":
                        result = self.run_baseline(model_key, prompt, benchmark["name"])
                    else:
                        result = self.run_rlm(model_key, prompt, benchmark["name"])
                    
                    self.results.append(result)
                    
                    status = "✅" if result.success else "❌"
                    self._log(f"  {status} {mode}: {result.total_time_seconds:.2f}s")
                    
                    # Pause between calls
                    pause = EXPERIMENT_CONFIG.get("pause_between_calls_seconds", 3)
                    time.sleep(pause)
                
                # Pause between benchmarks
                pause = EXPERIMENT_CONFIG.get("pause_between_benchmarks_seconds", 5)
                time.sleep(pause)
                
                # Save intermediate results
                if EXPERIMENT_CONFIG.get("save_intermediate_results", True):
                    self._save_results(suffix="_intermediate")
        
        # Save final results
        self._save_results()
        
        self._log(f"\n✨ Experiments complete! {len(self.results)} results saved.")
        return self.results
    
    def _save_results(self, suffix: str = ""):
        """Save results to JSON file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"results_{timestamp}{suffix}.json"
        filepath = self.output_dir / filename
        
        with open(filepath, "w") as f:
            json.dump(
                [asdict(r) for r in self.results],
                f,
                indent=2,
                ensure_ascii=False,
            )
        
        self._log(f"💾 Results saved to: {filepath}")
    
    def get_summary(self) -> dict:
        """Generate a summary of all results."""
        if not self.results:
            return {}
        
        summary = {
            "total_tests": len(self.results),
            "successful": len([r for r in self.results if r.success]),
            "failed": len([r for r in self.results if not r.success]),
            "by_model": {},
            "by_mode": {},
        }
        
        # Group by model
        for model_key in SLM_MODELS:
            model_results = [r for r in self.results if r.model_name == model_key]
            if model_results:
                summary["by_model"][model_key] = {
                    "total": len(model_results),
                    "success_rate": len([r for r in model_results if r.success]) / len(model_results),
                    "avg_time": sum(r.total_time_seconds for r in model_results) / len(model_results),
                }
        
        # Group by mode
        for mode in ["baseline", "rlm"]:
            mode_results = [r for r in self.results if r.mode == mode]
            if mode_results:
                summary["by_mode"][mode] = {
                    "total": len(mode_results),
                    "success_rate": len([r for r in mode_results if r.success]) / len(mode_results),
                    "avg_time": sum(r.total_time_seconds for r in mode_results) / len(mode_results),
                }
        
        return summary


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Run RLM + SLM experiments")
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=DEFAULT_MODEL,
        choices=list(SLM_MODELS.keys()),
        help="Model to test",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["baseline", "rlm", "both"],
        help="Mode to run",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick test with sample benchmark",
    )
    
    args = parser.parse_args()
    
    # Determine modes
    modes = ["baseline", "rlm"] if args.mode == "both" else [args.mode]
    
    # Sample benchmark for quick test
    benchmarks = [{
        "name": "quick_test",
        "prompt": "What is 2 + 2? Explain your reasoning step by step.",
    }]
    
    # Run experiments
    runner = SLMExperimentRunner(verbose=True)
    runner.run_experiment(
        models=[args.model],
        benchmarks=benchmarks,
        modes=modes,
    )
    
    # Print summary
    summary = runner.get_summary()
    print(f"\n📊 Summary: {summary}")


if __name__ == "__main__":
    main()
