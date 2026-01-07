"""Benchmark: Needle in a Haystack (S-NIAH)

Based on RULER (hsieh2024rulerwhatsrealcontext).
Find a specific phrase or value hidden in a large context of irrelevant text.
"""

import random
from dataclasses import dataclass
from typing import Optional


# Sample haystack texts (filler content)
HAYSTACK_TEXTS = [
    "The quick brown fox jumps over the lazy dog. ",
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit. ",
    "In a hole in the ground there lived a hobbit. ",
    "It was the best of times, it was the worst of times. ",
    "All happy families are alike; each unhappy family is unhappy in its own way. ",
    "Call me Ishmael. Some years ago—never mind how long precisely. ",
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. ",
    "The sky above the port was the color of television, tuned to a dead channel. ",
    "Happy families are all alike; every unhappy family is unhappy in its own way. ",
    "It was a bright cold day in April, and the clocks were striking thirteen. ",
    "Many years later, as he faced the firing squad, Colonel Aureliano Buendía was to remember that distant afternoon when his father took him to discover ice. ",
    "Ships at a distance have every man's wish on board. ",
    "I am an invisible man. ",
    "Someone must have slandered Josef K., for one morning, without having done anything truly wrong, he was arrested. ",
    "You don't know about me without you have read a book by the name of The Adventures of Tom Sawyer. ",
]

# Needle patterns
NEEDLE_PATTERNS = [
    ("Le code secret est: {value}", "ALPHA-{num}"),
    ("The magic number is {value}", "{num}"),
    ("Remember this key: {value}", "KEY-{num}-SECRET"),
    ("The password is: {value}", "P@ss{num}!"),
    ("Important: The answer is {value}", "ANSWER-{num}"),
]


@dataclass
class SNIAHTask:
    """A single Needle-in-a-Haystack task."""
    
    name: str
    context: str
    question: str
    expected_answer: str
    context_tokens: int  # Approximate
    needle_position: float  # 0.0 = start, 1.0 = end
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "prompt": f"{self.context}\n\n---\n\nQuestion: {self.question}",
            "expected_answer": self.expected_answer,
            "context_tokens": self.context_tokens,
            "metric": "exact_match",
            "difficulty": 1 if self.context_tokens < 16000 else 2,
        }


def generate_haystack(target_words: int) -> str:
    """Generate filler text of approximately target_words words."""
    haystack = ""
    while len(haystack.split()) < target_words:
        haystack += random.choice(HAYSTACK_TEXTS)
    return haystack


def generate_sniah_task(
    context_size: int = 16384,
    needle_position: Optional[float] = None,
    seed: Optional[int] = None,
) -> SNIAHTask:
    """
    Generate a Needle-in-a-Haystack task.
    
    Args:
        context_size: Approximate number of tokens for the context
        needle_position: Where to place needle (0.0=start, 0.5=middle, 1.0=end)
                        None = random position
        seed: Random seed for reproducibility
    
    Returns:
        SNIAHTask object
    """
    if seed is not None:
        random.seed(seed)
    
    # Choose needle pattern
    pattern, value_template = random.choice(NEEDLE_PATTERNS)
    secret_num = random.randint(1000, 9999)
    secret_value = value_template.format(num=secret_num)
    needle = pattern.format(value=secret_value)
    
    # Generate haystack (approximate: 1 token ≈ 0.75 words)
    target_words = int(context_size * 0.75)
    haystack = generate_haystack(target_words)
    
    # Determine needle position
    if needle_position is None:
        needle_position = random.random()
    
    # Insert needle
    insert_char = int(len(haystack) * needle_position)
    # Find a good break point (after a period)
    while insert_char < len(haystack) and haystack[insert_char] != '.':
        insert_char += 1
    insert_char = min(insert_char + 1, len(haystack))
    
    context = haystack[:insert_char] + f"\n\n{needle}\n\n" + haystack[insert_char:]
    
    # Generate question
    if "code secret" in needle.lower():
        question = "Quel est le code secret mentionné dans le texte?"
    elif "magic number" in needle.lower():
        question = "What is the magic number mentioned in the text?"
    elif "key" in needle.lower():
        question = "What is the key mentioned in the text?"
    elif "password" in needle.lower():
        question = "What is the password mentioned in the text?"
    else:
        question = "What is the important answer mentioned in the text?"
    
    return SNIAHTask(
        name=f"sniah_{context_size}_{int(needle_position*100)}pct",
        context=context,
        question=question,
        expected_answer=secret_value,
        context_tokens=context_size,
        needle_position=needle_position,
    )


def generate_sniah_suite(
    context_sizes: list[int] = [8192, 16384, 32768],
    positions: list[float] = [0.25, 0.5, 0.75],
    seed: int = 42,
) -> list[dict]:
    """
    Generate a suite of S-NIAH tasks.
    
    Args:
        context_sizes: List of context sizes to test
        positions: List of needle positions to test
        seed: Base random seed
    
    Returns:
        List of task dictionaries ready for the runner
    """
    tasks = []
    
    for i, size in enumerate(context_sizes):
        for j, pos in enumerate(positions):
            task = generate_sniah_task(
                context_size=size,
                needle_position=pos,
                seed=seed + i * 100 + j,
            )
            tasks.append(task.to_dict())
    
    return tasks


# Pre-generated tasks for testing
SNIAH_TASKS_SMALL = [
    generate_sniah_task(context_size=4096, seed=42).to_dict(),
    generate_sniah_task(context_size=8192, seed=43).to_dict(),
]

SNIAH_TASKS_MEDIUM = generate_sniah_suite(
    context_sizes=[8192, 16384],
    positions=[0.25, 0.5, 0.75],
    seed=42,
)

SNIAH_TASKS_FULL = generate_sniah_suite(
    context_sizes=[8192, 16384, 32768],
    positions=[0.1, 0.25, 0.5, 0.75, 0.9],
    seed=42,
)

# === TASKS FOR GRAPH REPRODUCTION (matching RLM paper) ===
# One task per context size, middle position (50%)
SNIAH_GRAPH_TASKS = {
    8192: generate_sniah_task(context_size=8192, needle_position=0.5, seed=100).to_dict(),
    16384: generate_sniah_task(context_size=16384, needle_position=0.5, seed=101).to_dict(),
    32768: generate_sniah_task(context_size=32768, needle_position=0.5, seed=102).to_dict(),
    65536: generate_sniah_task(context_size=65536, needle_position=0.5, seed=103).to_dict(),
}

def get_sniah_for_graph(context_sizes: list[int] = [8192, 16384, 32768, 65536]) -> list[dict]:
    """Get S-NIAH tasks for graph reproduction."""
    return [SNIAH_GRAPH_TASKS[size] for size in context_sizes if size in SNIAH_GRAPH_TASKS]


if __name__ == "__main__":
    # Test generation
    task = generate_sniah_task(context_size=4096, needle_position=0.5, seed=42)
    print(f"Task: {task.name}")
    print(f"Question: {task.question}")
    print(f"Expected: {task.expected_answer}")
    print(f"Context length: {len(task.context)} chars, ~{task.context_tokens} tokens")
    print(f"Needle position: {task.needle_position:.0%}")
    print(f"\nContext preview (first 500 chars):")
    print(task.context[:500])
