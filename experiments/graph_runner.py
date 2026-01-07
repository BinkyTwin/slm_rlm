"""Runner for RLM Graph Reproduction Experiments.

Executes S-NIAH, OOLONG, and OOLONG-Pairs benchmarks across multiple models
and context sizes to reproduce the RLM paper's comparison graph.
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional
import re

from openai import OpenAI

from config import (
    SLM_MODELS,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    RESULTS_DIR,
    CONTEXT_SIZES,
)
from rate_limiter import get_rate_limiter
from benchmarks.sniah import SNIAH_GRAPH_TASKS
from benchmarks.oolong_mini import OOLONG_GRAPH_TASKS, calculate_oolong_score
from benchmarks.oolong_pairs import OOLONG_PAIRS_GRAPH_TASKS, calculate_f1_score


# Models to test (32-64K context)
GRAPH_MODELS = [
    "olmo-3-7b-think",
    "olmo-3-32b-think",
    "rnj-1-instruct",
    "ministral-14b",
]

# Context sizes matching the paper's graph (8K, 16K, 32K, 64K)
GRAPH_CONTEXT_SIZES = [8192, 16384, 32768, 65536]


class GraphExperimentRunner:
    """Runs experiments for graph reproduction."""

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.rate_limiter = get_rate_limiter()
        self.client = OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=OPENROUTER_API_KEY,
        )
        self.results = []

    def log(self, msg: str, end: str = "\n"):
        if self.verbose:
            print(msg, end=end, flush=True)

    def run_baseline(self, model_key: str, prompt: str) -> tuple[bool, str, float]:
        """Run baseline (direct) call."""
        self.rate_limiter.wait_if_needed()

        model_config = SLM_MODELS[model_key]
        start = time.time()

        try:
            response = self.client.chat.completions.create(
                model=model_config["model_id"],
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2048,
            )
            output = response.choices[0].message.content
            elapsed = time.time() - start
            return True, output, elapsed
        except Exception as e:
            elapsed = time.time() - start
            return False, str(e), elapsed

    def run_rlm(self, model_key: str, prompt: str) -> tuple[bool, str, float]:
        """Run RLM call (with recursive execution)."""
        self.rate_limiter.wait_if_needed()

        model_config = SLM_MODELS[model_key]
        start = time.time()

        try:
            # Import RLM here to avoid issues if not installed
            from rlm import RLM

            rlm = RLM(
                backend="openrouter",
                backend_kwargs={
                    "model_name": model_config["model_id"],
                    "api_key": OPENROUTER_API_KEY,
                },
                environment="local",
                verbose=False,
            )

            completion = rlm.completion(prompt)
            output = str(completion.response) if completion else ""
            elapsed = time.time() - start
            return True, output, elapsed
        except Exception as e:
            elapsed = time.time() - start
            return False, str(e), elapsed

    def evaluate_sniah(self, output: str, task: dict) -> float:
        """Evaluate S-NIAH result (exact match)."""
        expected = task.get("expected_answer", "")
        # Check if expected answer appears in output
        if expected and expected in output:
            return 100.0
        return 0.0

    def evaluate_oolong(self, output: str, task: dict) -> float:
        """Evaluate OOLONG result."""
        try:
            # Try to extract JSON from output
            json_match = re.search(r'\{[^}]+\}', output)
            if json_match:
                predicted = json.loads(json_match.group())
                expected = task.get("expected_counts", {})
                score = calculate_oolong_score(predicted, expected)
                return score * 100
        except:
            pass
        return 0.0

    def evaluate_oolong_pairs(self, output: str, task: dict) -> float:
        """Evaluate OOLONG-Pairs result (F1 score)."""
        try:
            # Try to extract JSON array from output
            json_match = re.search(r'\[.*\]', output, re.DOTALL)
            if json_match:
                predicted = json.loads(json_match.group())
                expected = task.get("expected_pairs", [])
                f1 = calculate_f1_score(predicted, expected)
                return f1 * 100
        except:
            pass
        return 0.0

    def run_benchmark(
        self,
        benchmark_type: str,
        model_key: str,
        context_size: int,
        mode: str,  # "baseline" or "rlm"
    ) -> dict:
        """Run a single benchmark."""
        # Get task for this context size
        if benchmark_type == "sniah":
            task = SNIAH_GRAPH_TASKS.get(context_size)
            evaluate_fn = self.evaluate_sniah
        elif benchmark_type == "oolong":
            task = OOLONG_GRAPH_TASKS.get(context_size)
            evaluate_fn = self.evaluate_oolong
        elif benchmark_type == "oolong_pairs":
            task = OOLONG_PAIRS_GRAPH_TASKS.get(context_size)
            evaluate_fn = self.evaluate_oolong_pairs
        else:
            raise ValueError(f"Unknown benchmark: {benchmark_type}")

        if task is None:
            return {
                "success": False,
                "error": f"No task for context size {context_size}",
                "score": 0.0,
            }

        prompt = task.get("prompt", "")

        # Run baseline or RLM
        if mode == "baseline":
            success, output, elapsed = self.run_baseline(model_key, prompt)
        else:
            success, output, elapsed = self.run_rlm(model_key, prompt)

        # Evaluate
        score = evaluate_fn(output, task) if success else 0.0

        return {
            "benchmark": benchmark_type,
            "model": model_key,
            "context_size": context_size,
            "mode": mode,
            "success": success,
            "score": score,
            "time_seconds": elapsed,
            "output_preview": output[:500] if output else "",
            "timestamp": datetime.now().isoformat(),
        }

    def run_all_experiments(
        self,
        models: Optional[list[str]] = None,
        benchmarks: list[str] = ["sniah", "oolong", "oolong_pairs"],
        context_sizes: Optional[list[int]] = None,
        modes: list[str] = ["baseline", "rlm"],
    ) -> list[dict]:
        """Run all experiments for graph reproduction."""
        models = models or GRAPH_MODELS
        context_sizes = context_sizes or GRAPH_CONTEXT_SIZES

        total = len(models) * len(benchmarks) * len(context_sizes) * len(modes)
        self.log(f"🚀 Running {total} experiments...")
        self.log(f"   Models: {models}")
        self.log(f"   Benchmarks: {benchmarks}")
        self.log(f"   Context sizes: {context_sizes}")
        self.log(f"   Modes: {modes}")
        self.log("")

        count = 0
        for model in models:
            model_desc = SLM_MODELS.get(model, {}).get("description", model)
            self.log(f"\n{'='*60}")
            self.log(f"🤖 Model: {model_desc}")
            self.log(f"{'='*60}")

            # Check if model supports all context sizes
            max_ctx = SLM_MODELS.get(model, {}).get("context_window", 32768)
            valid_sizes = [s for s in context_sizes if s <= max_ctx]

            for benchmark in benchmarks:
                self.log(f"\n📊 Benchmark: {benchmark.upper()}")

                for ctx_size in valid_sizes:
                    for mode in modes:
                        count += 1
                        self.log(f"  [{count}/{total}] {ctx_size//1024}K {mode}...", end=" ")

                        result = self.run_benchmark(benchmark, model, ctx_size, mode)
                        self.results.append(result)

                        status = "✅" if result["success"] else "❌"
                        score = result["score"]
                        self.log(f"{status} Score: {score:.1f}%")

                        # Small pause between tests
                        time.sleep(2)

        self.log(f"\n✨ Completed {count} experiments!")
        return self.results

    def save_results(self, filename: Optional[str] = None) -> str:
        """Save results to JSON file."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"graph_results_{timestamp}.json"

        filepath = RESULTS_DIR / filename
        with open(filepath, "w") as f:
            json.dump(self.results, f, indent=2)

        self.log(f"💾 Results saved to: {filepath}")
        return str(filepath)

    def get_graph_data(self) -> dict:
        """Convert results to graph-ready format."""
        graph_data = {}

        for result in self.results:
            model = result["model"]
            benchmark = result["benchmark"]
            ctx = result["context_size"]
            mode = result["mode"]
            score = result["score"]

            key = f"{model}_{mode}"
            if key not in graph_data:
                graph_data[key] = {"sniah": {}, "oolong": {}, "oolong_pairs": {}}

            graph_data[key][benchmark][ctx] = score

        return graph_data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run RLM graph experiments")
    parser.add_argument("--model", type=str, help="Single model to test")
    parser.add_argument("--benchmark", type=str, help="Single benchmark to run")
    parser.add_argument("--quick", action="store_true", help="Quick test (8K only)")
    args = parser.parse_args()

    runner = GraphExperimentRunner(verbose=True)

    models = [args.model] if args.model else None
    benchmarks = [args.benchmark] if args.benchmark else ["sniah", "oolong", "oolong_pairs"]
    context_sizes = [8192] if args.quick else None

    results = runner.run_all_experiments(
        models=models,
        benchmarks=benchmarks,
        context_sizes=context_sizes,
    )

    runner.save_results()

    # Print summary
    print("\n📈 Summary by model/mode:")
    graph_data = runner.get_graph_data()
    for key, data in graph_data.items():
        print(f"\n  {key}:")
        for bench, scores in data.items():
            avg = sum(scores.values()) / len(scores) if scores else 0
            print(f"    {bench}: {avg:.1f}% avg")
