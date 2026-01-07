"""Generate comparison graphs matching the RLM paper format.

Creates a side-by-side comparison:
- Left panel: Baseline (direct LLM calls)
- Right panel: RLM (recursive calls)

X-axis: Input Context Length (log scale)
Y-axis: Score (%)
Lines: S-NIAH, OOLONG, OOLONG-Pairs
"""

import json
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from config import FIGURES_DIR, RESULTS_DIR


# Style settings matching the paper
COLORS = {
    "sniah": "#FF7F0E",  # Orange
    "oolong": "#1F77B4",  # Blue
    "oolong_pairs": "#1F77B4",  # Blue (same as OOLONG in paper)
}

MARKERS = {
    "sniah": "^",  # Triangle
    "oolong": "s",  # Square
    "oolong_pairs": "s",  # Square
}

LABELS = {
    "sniah": "S-NIAH",
    "oolong": "OOLONG",
    "oolong_pairs": "OOLONG-Pairs",
}


def load_results(filepath: Optional[str] = None) -> list[dict]:
    """Load results from JSON file."""
    if filepath is None:
        # Find most recent graph_results file
        result_files = list(RESULTS_DIR.glob("graph_results_*.json"))
        if not result_files:
            raise FileNotFoundError("No graph results found")
        filepath = max(result_files, key=lambda p: p.stat().st_mtime)

    with open(filepath) as f:
        return json.load(f)


def aggregate_results(results: list[dict], model: str) -> dict:
    """Aggregate results by benchmark, mode, and context size."""
    data = {
        "baseline": {"sniah": {}, "oolong": {}, "oolong_pairs": {}},
        "rlm": {"sniah": {}, "oolong": {}, "oolong_pairs": {}},
    }

    for r in results:
        if r["model"] != model:
            continue

        mode = r["mode"]
        benchmark = r["benchmark"]
        ctx = r["context_size"]
        score = r["score"]

        if mode in data and benchmark in data[mode]:
            data[mode][benchmark][ctx] = score

    return data


def generate_single_model_graph(
    results: list[dict],
    model: str,
    output_path: Optional[str] = None,
    title: Optional[str] = None,
):
    """Generate graph for a single model (Baseline vs RLM side by side)."""
    data = aggregate_results(results, model)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Context sizes for x-axis
    context_sizes = [8192, 16384, 32768, 65536]
    x_labels = ["8k", "16k", "32k", "64k"]

    for ax, mode, panel_title in [
        (ax1, "baseline", f"{model} (Baseline)"),
        (ax2, "rlm", f"RLM({model})"),
    ]:
        for benchmark in ["sniah", "oolong", "oolong_pairs"]:
            scores = data[mode].get(benchmark, {})
            if not scores:
                continue

            x_vals = []
            y_vals = []
            for ctx in context_sizes:
                if ctx in scores:
                    x_vals.append(ctx)
                    y_vals.append(scores[ctx])

            if x_vals:
                ax.plot(
                    x_vals,
                    y_vals,
                    marker=MARKERS[benchmark],
                    color=COLORS[benchmark],
                    label=LABELS[benchmark],
                    linewidth=2,
                    markersize=8,
                )

        # Styling
        ax.set_xscale("log", base=2)
        ax.set_xlim(4096, 131072)
        ax.set_ylim(0, 105)
        ax.set_xlabel("Input Context Length (log scale)", fontsize=12)
        ax.set_ylabel("Score (%)", fontsize=12)
        ax.set_title(panel_title, fontsize=14, fontweight="bold")
        ax.set_xticks(context_sizes)
        ax.set_xticklabels(x_labels)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left")

        # Add colored background regions (like in the paper)
        # Green region for high scores
        ax.axhspan(80, 105, alpha=0.1, color="green")
        # Red region for low scores
        ax.axhspan(0, 50, alpha=0.1, color="red")

    if title:
        fig.suptitle(title, fontsize=16, fontweight="bold", y=1.02)

    plt.tight_layout()

    if output_path is None:
        output_path = FIGURES_DIR / f"graph_{model}.png"

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"📊 Graph saved to: {output_path}")
    plt.close()

    return str(output_path)


def generate_comparison_graph(
    results: list[dict],
    models: list[str],
    output_path: Optional[str] = None,
):
    """Generate a multi-model comparison graph."""
    n_models = len(models)
    fig, axes = plt.subplots(n_models, 2, figsize=(14, 5 * n_models))

    if n_models == 1:
        axes = [axes]

    context_sizes = [8192, 16384, 32768, 65536]
    x_labels = ["8k", "16k", "32k", "64k"]

    for row, model in enumerate(models):
        data = aggregate_results(results, model)

        for col, (mode, panel_title) in enumerate([
            ("baseline", f"{model}"),
            ("rlm", f"RLM({model})"),
        ]):
            ax = axes[row][col]

            for benchmark in ["sniah", "oolong", "oolong_pairs"]:
                scores = data[mode].get(benchmark, {})
                if not scores:
                    continue

                x_vals = []
                y_vals = []
                for ctx in context_sizes:
                    if ctx in scores:
                        x_vals.append(ctx)
                        y_vals.append(scores[ctx])

                if x_vals:
                    ax.plot(
                        x_vals,
                        y_vals,
                        marker=MARKERS[benchmark],
                        color=COLORS[benchmark],
                        label=LABELS[benchmark],
                        linewidth=2,
                        markersize=8,
                    )

            # Styling
            ax.set_xscale("log", base=2)
            ax.set_xlim(4096, 131072)
            ax.set_ylim(0, 105)
            ax.set_xlabel("Input Context Length", fontsize=10)
            ax.set_ylabel("Score (%)", fontsize=10)
            ax.set_title(panel_title, fontsize=12, fontweight="bold")
            ax.set_xticks(context_sizes)
            ax.set_xticklabels(x_labels)
            ax.grid(True, alpha=0.3)

            if row == 0:
                ax.legend(loc="lower left", fontsize=9)

            # Background regions
            ax.axhspan(80, 105, alpha=0.08, color="green")
            ax.axhspan(0, 50, alpha=0.08, color="red")

    plt.tight_layout()

    if output_path is None:
        output_path = FIGURES_DIR / "graph_all_models.png"

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"📊 Comparison graph saved to: {output_path}")
    plt.close()

    return str(output_path)


def generate_summary_table(results: list[dict]) -> str:
    """Generate a summary table of results."""
    from collections import defaultdict

    # Aggregate by model, benchmark, mode
    summary = defaultdict(lambda: defaultdict(dict))

    for r in results:
        key = (r["model"], r["benchmark"], r["mode"])
        ctx = r["context_size"]
        summary[key][ctx] = r["score"]

    # Build table
    lines = ["# Results Summary", "", "| Model | Benchmark | Mode | 8K | 16K | 32K | 64K | Avg |", "|-------|-----------|------|-----|-----|-----|-----|-----|"]

    for (model, bench, mode), scores in sorted(summary.items()):
        avg = sum(scores.values()) / len(scores) if scores else 0
        row = f"| {model} | {bench} | {mode} | "
        for ctx in [8192, 16384, 32768, 65536]:
            row += f"{scores.get(ctx, '-'):.0f} | " if ctx in scores else "- | "
        row += f"{avg:.1f} |"
        lines.append(row)

    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate RLM comparison graphs")
    parser.add_argument("--input", type=str, help="Input JSON results file")
    parser.add_argument("--model", type=str, help="Generate graph for single model")
    parser.add_argument("--all", action="store_true", help="Generate comparison graph for all models")
    args = parser.parse_args()

    try:
        results = load_results(args.input)
        print(f"📂 Loaded {len(results)} results")

        # Get unique models
        models = list(set(r["model"] for r in results))
        print(f"   Models: {models}")

        if args.model:
            generate_single_model_graph(results, args.model)
        elif args.all or len(models) > 1:
            generate_comparison_graph(results, models)
        else:
            for model in models:
                generate_single_model_graph(results, model)

        # Print summary table
        print("\n" + generate_summary_table(results))

    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("   Run graph_runner.py first to generate results.")
