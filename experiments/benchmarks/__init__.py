"""Benchmarks package for SLM + RLM experiments."""

from .sniah import (
    SNIAH_TASKS_SMALL,
    SNIAH_TASKS_MEDIUM,
    SNIAH_TASKS_FULL,
    generate_sniah_task,
)

from .oolong_mini import (
    OOLONG_TASKS_SMALL,
    OOLONG_TASKS_MEDIUM,
    OOLONG_TASKS_FULL,
    generate_oolong_task,
    calculate_oolong_score,
)

from .reasoning import (
    REASONING_TASKS,
    REASONING_TASKS_QUICK,
    REASONING_TASKS_MEDIUM,
    REASONING_TASKS_FULL,
    REASONING_TASKS_HARD,
    get_tasks_by_difficulty,
)


# All benchmarks combined
ALL_BENCHMARKS = {
    "sniah_small": SNIAH_TASKS_SMALL,
    "sniah_medium": SNIAH_TASKS_MEDIUM,
    "sniah_full": SNIAH_TASKS_FULL,
    "oolong_small": OOLONG_TASKS_SMALL,
    "oolong_medium": OOLONG_TASKS_MEDIUM,
    "oolong_full": OOLONG_TASKS_FULL,
    "reasoning_quick": REASONING_TASKS_QUICK,
    "reasoning_medium": REASONING_TASKS_MEDIUM,
    "reasoning_full": REASONING_TASKS_FULL,
    "reasoning_hard": REASONING_TASKS_HARD,
}


def get_benchmark_suite(name: str = "quick") -> list:
    """
    Get a predefined benchmark suite.
    
    Args:
        name: Suite name - "quick", "medium", "full", or "all"
    
    Returns:
        List of benchmark tasks
    """
    suites = {
        "quick": SNIAH_TASKS_SMALL[:1] + REASONING_TASKS_QUICK,
        "medium": SNIAH_TASKS_MEDIUM + OOLONG_TASKS_SMALL + REASONING_TASKS_MEDIUM,
        "full": SNIAH_TASKS_FULL + OOLONG_TASKS_FULL + REASONING_TASKS_FULL,
        "all": SNIAH_TASKS_FULL + OOLONG_TASKS_FULL + REASONING_TASKS,
    }
    
    if name not in suites:
        raise ValueError(f"Unknown suite: {name}. Available: {list(suites.keys())}")
    
    return suites[name]


__all__ = [
    # S-NIAH
    "SNIAH_TASKS_SMALL",
    "SNIAH_TASKS_MEDIUM", 
    "SNIAH_TASKS_FULL",
    "generate_sniah_task",
    # OOLONG
    "OOLONG_TASKS_SMALL",
    "OOLONG_TASKS_MEDIUM",
    "OOLONG_TASKS_FULL",
    "generate_oolong_task",
    "calculate_oolong_score",
    # Reasoning
    "REASONING_TASKS",
    "REASONING_TASKS_QUICK",
    "REASONING_TASKS_MEDIUM",
    "REASONING_TASKS_FULL",
    "REASONING_TASKS_HARD",
    "get_tasks_by_difficulty",
    # Combined
    "ALL_BENCHMARKS",
    "get_benchmark_suite",
]
