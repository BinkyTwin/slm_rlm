"""Benchmark: OOLONG-Pairs (Pairwise Aggregation)

Based on OOLONG-Pairs from the RLM paper.
Requires analyzing pairs of items to find relationships.
Complexity: O(n²) - scales quadratically with input length.

Metric: F1 Score over identified pairs.
"""

import random
from dataclasses import dataclass
from typing import Optional
from itertools import combinations


# Items with properties for pair matching
ITEMS_DATABASE = {
    "cities": [
        {"name": "Paris", "country": "France", "continent": "Europe", "type": "capital"},
        {"name": "London", "country": "UK", "continent": "Europe", "type": "capital"},
        {"name": "Tokyo", "country": "Japan", "continent": "Asia", "type": "capital"},
        {"name": "New York", "country": "USA", "continent": "North America", "type": "city"},
        {"name": "Sydney", "country": "Australia", "continent": "Oceania", "type": "city"},
        {"name": "Berlin", "country": "Germany", "continent": "Europe", "type": "capital"},
        {"name": "Rome", "country": "Italy", "continent": "Europe", "type": "capital"},
        {"name": "Beijing", "country": "China", "continent": "Asia", "type": "capital"},
        {"name": "Moscow", "country": "Russia", "continent": "Europe", "type": "capital"},
        {"name": "Cairo", "country": "Egypt", "continent": "Africa", "type": "capital"},
    ],
    "scientists": [
        {"name": "Einstein", "field": "physics", "century": "20th", "nationality": "German"},
        {"name": "Newton", "field": "physics", "century": "17th", "nationality": "British"},
        {"name": "Darwin", "field": "biology", "century": "19th", "nationality": "British"},
        {"name": "Curie", "field": "chemistry", "century": "20th", "nationality": "Polish"},
        {"name": "Hawking", "field": "physics", "century": "20th", "nationality": "British"},
        {"name": "Tesla", "field": "engineering", "century": "19th", "nationality": "Serbian"},
        {"name": "Pasteur", "field": "biology", "century": "19th", "nationality": "French"},
        {"name": "Feynman", "field": "physics", "century": "20th", "nationality": "American"},
    ],
    "languages": [
        {"name": "Python", "paradigm": "multi", "typing": "dynamic", "use": "general"},
        {"name": "JavaScript", "paradigm": "multi", "typing": "dynamic", "use": "web"},
        {"name": "Java", "paradigm": "OOP", "typing": "static", "use": "enterprise"},
        {"name": "C++", "paradigm": "multi", "typing": "static", "use": "systems"},
        {"name": "Rust", "paradigm": "multi", "typing": "static", "use": "systems"},
        {"name": "Go", "paradigm": "procedural", "typing": "static", "use": "backend"},
        {"name": "Ruby", "paradigm": "OOP", "typing": "dynamic", "use": "web"},
        {"name": "Swift", "paradigm": "multi", "typing": "static", "use": "mobile"},
    ],
}


@dataclass
class OOLONGPairsTask:
    """A pairwise aggregation task."""

    name: str
    context: str
    question: str
    items: list[dict]
    matching_property: str
    expected_pairs: list[tuple[str, str]]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "prompt": f"{self.context}\n\n---\n\n{self.question}",
            "expected_pairs": self.expected_pairs,
            "items": self.items,
            "matching_property": self.matching_property,
            "metric": "f1_score",
            "difficulty": 3,
        }


def generate_oolong_pairs_task(
    category: str = "cities",
    match_property: str = "continent",
    num_items: int = 10,
    seed: Optional[int] = None,
) -> OOLONGPairsTask:
    """
    Generate an OOLONG-Pairs task.

    Args:
        category: Category of items to use
        match_property: Property to match pairs on
        num_items: Number of items to include
        seed: Random seed

    Returns:
        OOLONGPairsTask object
    """
    if seed is not None:
        random.seed(seed)

    # Get items
    all_items = ITEMS_DATABASE.get(category, ITEMS_DATABASE["cities"])
    items = random.sample(all_items, min(num_items, len(all_items)))

    # Build context with item descriptions
    context = f"Dataset of {category}:\n\n"
    for i, item in enumerate(items):
        context += f"[{i}] {item['name']}: "
        props = [f"{k}={v}" for k, v in item.items() if k != "name"]
        context += ", ".join(props) + "\n"

    # Find expected pairs (items sharing the match_property)
    expected_pairs = []
    for (i, item1), (j, item2) in combinations(enumerate(items), 2):
        if item1.get(match_property) == item2.get(match_property):
            expected_pairs.append((item1["name"], item2["name"]))

    # Build question
    question = f"""Analyze all pairs of {category} in the dataset above.
Find ALL pairs that share the same {match_property}.

Return your answer as a JSON array of pairs, where each pair is [name1, name2].
Format: [["name1", "name2"], ["name3", "name4"], ...]

Only return the JSON array, nothing else."""

    return OOLONGPairsTask(
        name=f"oolong_pairs_{category}_{num_items}",
        context=context,
        question=question,
        items=items,
        matching_property=match_property,
        expected_pairs=expected_pairs,
    )


def calculate_f1_score(predicted: list, expected: list) -> float:
    """
    Calculate F1 score for pair predictions.

    Args:
        predicted: List of predicted pairs
        expected: List of expected pairs

    Returns:
        F1 score between 0 and 1
    """
    # Normalize pairs (sort names within each pair)
    pred_set = set(tuple(sorted(p)) for p in predicted)
    exp_set = set(tuple(sorted(p)) for p in expected)

    if len(pred_set) == 0 and len(exp_set) == 0:
        return 1.0
    if len(pred_set) == 0 or len(exp_set) == 0:
        return 0.0

    true_positives = len(pred_set & exp_set)
    precision = true_positives / len(pred_set) if pred_set else 0
    recall = true_positives / len(exp_set) if exp_set else 0

    if precision + recall == 0:
        return 0.0

    return 2 * (precision * recall) / (precision + recall)


def generate_oolong_pairs_suite(
    categories: list[str] = ["cities", "scientists", "languages"],
    seed: int = 42,
) -> list[dict]:
    """Generate a suite of OOLONG-Pairs tasks."""
    tasks = []

    configs = [
        ("cities", "continent", 8),
        ("cities", "type", 10),
        ("scientists", "field", 8),
        ("scientists", "century", 8),
        ("languages", "typing", 8),
        ("languages", "paradigm", 8),
    ]

    for i, (cat, prop, n) in enumerate(configs):
        task = generate_oolong_pairs_task(
            category=cat,
            match_property=prop,
            num_items=n,
            seed=seed + i,
        )
        tasks.append(task.to_dict())

    return tasks


# Pre-generated tasks
OOLONG_PAIRS_TASKS_SMALL = [
    generate_oolong_pairs_task("cities", "continent", 6, seed=42).to_dict(),
    generate_oolong_pairs_task("scientists", "field", 6, seed=43).to_dict(),
]

OOLONG_PAIRS_TASKS_MEDIUM = generate_oolong_pairs_suite(seed=42)

OOLONG_PAIRS_TASKS_FULL = generate_oolong_pairs_suite(seed=42) + [
    generate_oolong_pairs_task("cities", "continent", 10, seed=100).to_dict(),
    generate_oolong_pairs_task("scientists", "nationality", 8, seed=101).to_dict(),
]


# === TASKS FOR GRAPH REPRODUCTION ===
# Scale items based on context size
# More items = more pairs = O(n²) complexity
CONTEXT_TO_ITEMS = {
    8192: 10,   # 10 items = 45 possible pairs
    16384: 15,  # 15 items = 105 possible pairs
    32768: 20,  # 20 items = 190 possible pairs
    65536: 25,  # 25 items = 300 possible pairs
}

def _create_extended_items(n: int, seed: int) -> list[dict]:
    """Create n items by extending the base dataset."""
    random.seed(seed)

    # Combine all items
    all_items = []
    for cat_items in ITEMS_DATABASE.values():
        all_items.extend(cat_items)

    # Add synthetic items if needed
    continents = ["Europe", "Asia", "Africa", "North America", "South America", "Oceania"]
    types = ["capital", "city", "town"]

    while len(all_items) < n:
        all_items.append({
            "name": f"City_{len(all_items)}",
            "continent": random.choice(continents),
            "type": random.choice(types),
            "country": f"Country_{len(all_items)}",
        })

    return random.sample(all_items, n)


def generate_oolong_pairs_for_context(context_size: int, seed: int = 300) -> dict:
    """Generate OOLONG-Pairs task for specific context size."""
    num_items = CONTEXT_TO_ITEMS.get(context_size, 10)
    items = _create_extended_items(num_items, seed)

    # Build context
    context = "Dataset of locations:\n\n"
    for i, item in enumerate(items):
        context += f"[{i}] {item.get('name', f'Item_{i}')}: "
        props = [f"{k}={v}" for k, v in item.items() if k != "name"]
        context += ", ".join(props) + "\n"

    # Find pairs sharing continent
    expected_pairs = []
    for (i, item1), (j, item2) in combinations(enumerate(items), 2):
        if item1.get("continent") == item2.get("continent"):
            expected_pairs.append((item1.get("name", f"Item_{i}"), item2.get("name", f"Item_{j}")))

    question = """Analyze all pairs of locations in the dataset above.
Find ALL pairs that are on the SAME continent.

Return your answer as a JSON array of pairs, where each pair is [name1, name2].
Format: [["name1", "name2"], ["name3", "name4"], ...]

Only return the JSON array, nothing else."""

    return {
        "name": f"oolong_pairs_{context_size}",
        "prompt": f"{context}\n\n---\n\n{question}",
        "expected_pairs": expected_pairs,
        "num_items": num_items,
        "num_expected_pairs": len(expected_pairs),
        "context_size": context_size,
        "metric": "f1_score",
        "difficulty": 3,
    }


OOLONG_PAIRS_GRAPH_TASKS = {
    size: generate_oolong_pairs_for_context(size, seed=300 + i)
    for i, size in enumerate(CONTEXT_TO_ITEMS.keys())
}


def get_oolong_pairs_for_graph(context_sizes: list[int] = [8192, 16384, 32768, 65536]) -> list[dict]:
    """Get OOLONG-Pairs tasks for graph reproduction."""
    return [OOLONG_PAIRS_GRAPH_TASKS[size] for size in context_sizes if size in OOLONG_PAIRS_GRAPH_TASKS]


if __name__ == "__main__":
    # Test generation
    task = generate_oolong_pairs_task("cities", "continent", 8, seed=42)
    print(f"Task: {task.name}")
    print(f"Items: {len(task.items)}")
    print(f"Expected pairs: {len(task.expected_pairs)}")
    print(f"\nContext:\n{task.context}")
    print(f"\nQuestion:\n{task.question}")
    print(f"\nExpected pairs: {task.expected_pairs}")

    # Test scoring
    print("\n\nScoring test:")
    perfect_score = calculate_f1_score(task.expected_pairs, task.expected_pairs)
    print(f"Perfect match F1: {perfect_score:.4f}")

    partial_pred = task.expected_pairs[:len(task.expected_pairs)//2]
    partial_score = calculate_f1_score(partial_pred, task.expected_pairs)
    print(f"Partial match F1: {partial_score:.4f}")

    # Test graph tasks
    print("\n\nGraph tasks:")
    for size, task in OOLONG_PAIRS_GRAPH_TASKS.items():
        print(f"  {size}: {task['num_items']} items, {task['num_expected_pairs']} expected pairs")
