"""Analysis and visualization of RLM + SLM experiment results."""

import json
from pathlib import Path
from datetime import datetime
from typing import Optional
import pandas as pd

# Optional imports for visualization
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False
    print("⚠️ matplotlib/seaborn not installed. Plotting disabled.")

from config import RESULTS_DIR, FIGURES_DIR, SLM_MODELS


def load_results(results_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Load all result files from the results directory.
    
    Args:
        results_dir: Path to results directory (default: RESULTS_DIR)
    
    Returns:
        DataFrame with all results
    """
    results_dir = results_dir or RESULTS_DIR
    all_results = []
    
    for f in sorted(Path(results_dir).glob("results_*.json")):
        # Skip intermediate files
        if "_intermediate" in f.name:
            continue
        
        with open(f) as file:
            data = json.load(file)
            # Add source file info
            for item in data:
                item["source_file"] = f.name
            all_results.extend(data)
    
    if not all_results:
        print(f"⚠️ No results found in {results_dir}")
        return pd.DataFrame()
    
    df = pd.DataFrame(all_results)
    print(f"📊 Loaded {len(df)} results from {len(list(results_dir.glob('results_*.json')))} files")
    return df


def calculate_metrics(df: pd.DataFrame) -> dict:
    """
    Calculate key comparison metrics.
    
    Args:
        df: DataFrame with experiment results
    
    Returns:
        Dict with calculated metrics
    """
    if df.empty:
        return {}
    
    metrics = {
        "total_experiments": len(df),
        "models_tested": df["model_name"].nunique(),
        "benchmarks_tested": df["benchmark_name"].nunique(),
    }
    
    # Success rate by mode
    for mode in ["baseline", "rlm"]:
        mode_df = df[df["mode"] == mode]
        if not mode_df.empty:
            metrics[f"{mode}_success_rate"] = mode_df["success"].mean()
            metrics[f"{mode}_avg_time"] = mode_df["total_time_seconds"].mean()
    
    # RLM improvement
    if "baseline_success_rate" in metrics and "rlm_success_rate" in metrics:
        metrics["rlm_improvement"] = metrics["rlm_success_rate"] - metrics["baseline_success_rate"]
    
    # Per-model metrics
    metrics["by_model"] = {}
    for model in df["model_name"].unique():
        model_df = df[df["model_name"] == model]
        baseline = model_df[model_df["mode"] == "baseline"]
        rlm = model_df[model_df["mode"] == "rlm"]
        
        metrics["by_model"][model] = {
            "baseline_success": baseline["success"].mean() if not baseline.empty else 0,
            "rlm_success": rlm["success"].mean() if not rlm.empty else 0,
            "baseline_time": baseline["total_time_seconds"].mean() if not baseline.empty else 0,
            "rlm_time": rlm["total_time_seconds"].mean() if not rlm.empty else 0,
        }
    
    return metrics


def plot_comparison(df: pd.DataFrame, output_dir: Optional[Path] = None):
    """
    Generate comparison visualizations.
    
    Args:
        df: DataFrame with experiment results
        output_dir: Directory to save figures (default: FIGURES_DIR)
    """
    if not HAS_PLOTTING:
        print("⚠️ Plotting libraries not available")
        return
    
    if df.empty:
        print("⚠️ No data to plot")
        return
    
    output_dir = output_dir or FIGURES_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette("husl")
    
    # 1. Success rate comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    
    success_by_mode = df.groupby(["model_name", "mode"])["success"].mean().unstack()
    success_by_mode.plot(kind="bar", ax=ax, width=0.8)
    
    ax.set_title("Success Rate: Baseline vs RLM", fontsize=14, fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("Success Rate")
    ax.set_ylim(0, 1.1)
    ax.legend(title="Mode", loc="upper right")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    
    # Add value labels
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f%%", label_type="edge", fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_dir / "success_rate_comparison.png", dpi=300)
    plt.close()
    print(f"📈 Saved: success_rate_comparison.png")
    
    # 2. Time comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    
    time_by_mode = df.groupby(["model_name", "mode"])["total_time_seconds"].mean().unstack()
    time_by_mode.plot(kind="bar", ax=ax, width=0.8)
    
    ax.set_title("Average Execution Time: Baseline vs RLM", fontsize=14, fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("Time (seconds)")
    ax.legend(title="Mode", loc="upper right")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    
    plt.tight_layout()
    plt.savefig(output_dir / "time_comparison.png", dpi=300)
    plt.close()
    print(f"📈 Saved: time_comparison.png")
    
    # 3. Success by benchmark
    if df["benchmark_name"].nunique() > 1:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        success_by_bench = df.groupby(["benchmark_name", "mode"])["success"].mean().unstack()
        success_by_bench.plot(kind="bar", ax=ax, width=0.8)
        
        ax.set_title("Success Rate by Benchmark", fontsize=14, fontweight="bold")
        ax.set_xlabel("Benchmark")
        ax.set_ylabel("Success Rate")
        ax.set_ylim(0, 1.1)
        ax.legend(title="Mode", loc="upper right")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        
        plt.tight_layout()
        plt.savefig(output_dir / "success_by_benchmark.png", dpi=300)
        plt.close()
        print(f"📈 Saved: success_by_benchmark.png")


def generate_report(
    df: pd.DataFrame,
    output_file: Optional[Path] = None,
) -> str:
    """
    Generate a Markdown report of the results.
    
    Args:
        df: DataFrame with experiment results
        output_file: Path to save report (default: RESULTS_DIR/REPORT.md)
    
    Returns:
        Report content as string
    """
    output_file = output_file or (RESULTS_DIR.parent / "REPORT.md")
    metrics = calculate_metrics(df)
    
    report = f"""# 📊 RLM + SLM Experiment Report

**Generated**: {datetime.now().strftime("%Y-%m-%d %H:%M")}
**Total Experiments**: {metrics.get('total_experiments', 0)}
**Models Tested**: {metrics.get('models_tested', 0)}
**Benchmarks**: {metrics.get('benchmarks_tested', 0)}

---

## 🏆 Overall Results

| Metric | Baseline | RLM | Difference |
|--------|----------|-----|------------|
| Success Rate | {metrics.get('baseline_success_rate', 0):.1%} | {metrics.get('rlm_success_rate', 0):.1%} | {metrics.get('rlm_improvement', 0):+.1%} |
| Avg Time (s) | {metrics.get('baseline_avg_time', 0):.2f} | {metrics.get('rlm_avg_time', 0):.2f} | - |

---

## 📈 Results by Model

| Model | Baseline Success | RLM Success | Improvement | Baseline Time | RLM Time |
|-------|------------------|-------------|-------------|---------------|----------|
"""
    
    for model, data in metrics.get("by_model", {}).items():
        improvement = data["rlm_success"] - data["baseline_success"]
        report += f"| {model} | {data['baseline_success']:.1%} | {data['rlm_success']:.1%} | {improvement:+.1%} | {data['baseline_time']:.2f}s | {data['rlm_time']:.2f}s |\n"
    
    report += """
---

## 🔍 Key Findings

### Does RLM improve SLM performance?

"""
    
    if metrics.get("rlm_improvement", 0) > 0:
        report += f"**Yes!** RLM improved success rate by {metrics.get('rlm_improvement', 0):.1%} on average.\n\n"
    elif metrics.get("rlm_improvement", 0) < 0:
        report += f"**No.** RLM decreased success rate by {abs(metrics.get('rlm_improvement', 0)):.1%} on average.\n\n"
    else:
        report += "**Neutral.** RLM did not significantly change success rate.\n\n"
    
    report += """### Which models benefit most from RLM?

"""
    
    # Find best improvement
    if metrics.get("by_model"):
        improvements = {
            model: data["rlm_success"] - data["baseline_success"]
            for model, data in metrics["by_model"].items()
        }
        best_model = max(improvements, key=improvements.get)
        report += f"**{best_model}** showed the best improvement with RLM ({improvements[best_model]:+.1%}).\n\n"
    
    report += """---

## 📋 Methodology

- **Framework**: RLM (github.com/alexzhang13/rlm)
- **Provider**: OpenRouter (free tier models)
- **Environment**: Docker (isolated code execution)
- **Benchmarks**: S-NIAH, OOLONG-Mini, Multi-step Reasoning

---

## 📊 Visualizations

![Success Rate Comparison](figures/success_rate_comparison.png)

![Time Comparison](figures/time_comparison.png)

---

*Report generated automatically from experiment results.*
"""
    
    # Save report
    with open(output_file, "w") as f:
        f.write(report)
    
    print(f"📄 Report saved to: {output_file}")
    return report


def main():
    """CLI entry point for analysis."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze RLM + SLM experiment results")
    parser.add_argument(
        "--results-dir", "-r",
        type=str,
        default=str(RESULTS_DIR),
        help="Directory containing result files",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating plots",
    )
    
    args = parser.parse_args()
    
    # Load results
    df = load_results(Path(args.results_dir))
    
    if df.empty:
        print("❌ No results to analyze")
        return
    
    # Calculate metrics
    print("\n📊 Calculating metrics...")
    metrics = calculate_metrics(df)
    
    print(f"\n✅ Success Rates:")
    print(f"   Baseline: {metrics.get('baseline_success_rate', 0):.1%}")
    print(f"   RLM: {metrics.get('rlm_success_rate', 0):.1%}")
    print(f"   Improvement: {metrics.get('rlm_improvement', 0):+.1%}")
    
    # Generate plots
    if not args.no_plots and HAS_PLOTTING:
        print("\n📈 Generating visualizations...")
        plot_comparison(df)
    
    # Generate report
    print("\n📝 Generating report...")
    generate_report(df)
    
    print("\n✨ Analysis complete!")


if __name__ == "__main__":
    main()
