"""Benchmark: OOLONG-Mini (Semantic Aggregation)

Adapted from OOLONG (bertsch2025oolongevaluatinglongcontext).
Classify and aggregate semantic categories from a dataset.
"""

import random
from dataclasses import dataclass
from typing import Optional
from collections import Counter


# TREC-style labels (used in original OOLONG)
TREC_LABELS = [
    "description and abstract concept",
    "entity",
    "human being", 
    "numeric value",
    "location",
    "abbreviation",
]

# Sample questions by category
QUESTIONS_BY_CATEGORY = {
    "description and abstract concept": [
        "What is photosynthesis?",
        "What is the meaning of life?",
        "What is democracy?",
        "What is artificial intelligence?",
        "What is the theory of relativity?",
        "What is quantum mechanics?",
        "What is climate change?",
        "What is evolution?",
        "What is capitalism?",
        "What is philosophy?",
    ],
    "entity": [
        "What is the Eiffel Tower?",
        "What is the Great Wall of China?",
        "What is the Mona Lisa?",
        "What is Bitcoin?",
        "What is the United Nations?",
        "What is NASA?",
        "What is the Internet?",
        "What is the Taj Mahal?",
        "What is Mount Everest?",
        "What is the Amazon Rainforest?",
    ],
    "human being": [
        "Who invented the telephone?",
        "Who wrote Romeo and Juliet?",
        "Who was the first president of the United States?",
        "Who discovered penicillin?",
        "Who painted the Sistine Chapel?",
        "Who founded Microsoft?",
        "Who was the first person on the moon?",
        "Who wrote the theory of evolution?",
        "Who invented the light bulb?",
        "Who was Napoleon Bonaparte?",
    ],
    "numeric value": [
        "How many planets are in the solar system?",
        "What is the speed of light?",
        "How many continents are there?",
        "What is the population of Earth?",
        "How many bones are in the human body?",
        "What is the boiling point of water?",
        "How many days are in a year?",
        "What is the distance to the moon?",
        "How many elements are in the periodic table?",
        "What is the age of the universe?",
    ],
    "location": [
        "What is the capital of France?",
        "Where is the Amazon River?",
        "What is the largest country in the world?",
        "Where is Silicon Valley?",
        "What is the capital of Japan?",
        "Where is the Sahara Desert?",
        "What is the smallest country in the world?",
        "Where is the Great Barrier Reef?",
        "What is the capital of Australia?",
        "Where is Antarctica?",
    ],
    "abbreviation": [
        "What does NASA stand for?",
        "What does DNA mean?",
        "What is the full form of CPU?",
        "What does UNESCO stand for?",
        "What is the meaning of HTTP?",
        "What does AI stand for?",
        "What is the full form of RAM?",
        "What does CEO mean?",
        "What is the abbreviation for United States of America?",
        "What does PhD stand for?",
    ],
}


@dataclass
class OOLONGTask:
    """A single OOLONG-style aggregation task."""
    
    name: str
    context: str
    question: str
    entries: list[dict]  # List of {id, question, true_label}
    expected_counts: dict[str, int]  # {label: count}
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "prompt": f"{self.context}\n\n---\n\n{self.question}",
            "expected_counts": self.expected_counts,
            "entries": self.entries,
            "metric": "oolong_score",
            "difficulty": 2 if len(self.entries) < 256 else 3,
        }


def generate_oolong_task(
    num_entries: int = 256,
    seed: Optional[int] = None,
) -> OOLONGTask:
    """
    Generate an OOLONG-style semantic classification task.
    
    Args:
        num_entries: Number of questions to include
        seed: Random seed for reproducibility
    
    Returns:
        OOLONGTask object
    """
    if seed is not None:
        random.seed(seed)
    
    # Generate entries with random categories
    all_questions = []
    for label in TREC_LABELS:
        for q in QUESTIONS_BY_CATEGORY[label]:
            all_questions.append((q, label))
    
    # Sample questions (with replacement if needed)
    entries = []
    for i in range(num_entries):
        q, label = random.choice(all_questions)
        entries.append({
            "id": i,
            "question": q,
            "true_label": label,
        })
    
    # Build context
    context = "Dataset of questions to classify:\n\n"
    for e in entries:
        context += f"[ID:{e['id']}] {e['question']}\n"
    
    # Expected counts
    expected_counts = Counter(e["true_label"] for e in entries)
    
    # Build question
    labels_str = ", ".join(TREC_LABELS)
    question = f"""For each question above, classify it into one of these categories:
{labels_str}

Then count how many questions belong to each category.
Return your answer as a JSON object with the format:
{{"category_name": count, ...}}

Only return the JSON object, nothing else."""

    return OOLONGTask(
        name=f"oolong_mini_{num_entries}",
        context=context,
        question=question,
        entries=entries,
        expected_counts=dict(expected_counts),
    )


def calculate_oolong_score(predicted: dict, expected: dict) -> float:
    """
    Calculate OOLONG score.
    
    Score = 0.75^|y - ŷ| for each category, then average.
    
    Args:
        predicted: Dict of {category: predicted_count}
        expected: Dict of {category: expected_count}
    
    Returns:
        Score between 0 and 1
    """
    scores = []
    
    for label in TREC_LABELS:
        pred = predicted.get(label, 0)
        exp = expected.get(label, 0)
        error = abs(pred - exp)
        score = 0.75 ** error
        scores.append(score)
    
    return sum(scores) / len(scores) if scores else 0.0


def generate_oolong_suite(
    sizes: list[int] = [128, 256, 512],
    seed: int = 42,
) -> list[dict]:
    """
    Generate a suite of OOLONG tasks.
    
    Args:
        sizes: List of entry counts to test
        seed: Base random seed
    
    Returns:
        List of task dictionaries
    """
    tasks = []
    
    for i, size in enumerate(sizes):
        task = generate_oolong_task(num_entries=size, seed=seed + i)
        tasks.append(task.to_dict())
    
    return tasks


# Pre-generated tasks
OOLONG_TASKS_SMALL = [
    generate_oolong_task(num_entries=64, seed=42).to_dict(),
    generate_oolong_task(num_entries=128, seed=43).to_dict(),
]

OOLONG_TASKS_MEDIUM = generate_oolong_suite(
    sizes=[128, 256],
    seed=42,
)

OOLONG_TASKS_FULL = generate_oolong_suite(
    sizes=[128, 256, 512, 1024],
    seed=42,
)

# === TASKS FOR GRAPH REPRODUCTION (matching RLM paper) ===
# Map context size to number of entries (approx 50 chars per entry)
# 8K tokens ≈ 100 entries, 16K ≈ 200, 32K ≈ 400, 64K ≈ 800
CONTEXT_TO_ENTRIES = {
    8192: 100,
    16384: 200,
    32768: 400,
    65536: 800,
}

OOLONG_GRAPH_TASKS = {
    size: generate_oolong_task(num_entries=entries, seed=200 + i).to_dict()
    for i, (size, entries) in enumerate(CONTEXT_TO_ENTRIES.items())
}

def get_oolong_for_graph(context_sizes: list[int] = [8192, 16384, 32768, 65536]) -> list[dict]:
    """Get OOLONG tasks for graph reproduction."""
    tasks = []
    for size in context_sizes:
        if size in OOLONG_GRAPH_TASKS:
            task = OOLONG_GRAPH_TASKS[size].copy()
            task["context_size"] = size
            tasks.append(task)
    return tasks


if __name__ == "__main__":
    # Test generation
    task = generate_oolong_task(num_entries=50, seed=42)
    print(f"Task: {task.name}")
    print(f"Entries: {len(task.entries)}")
    print(f"Expected counts: {task.expected_counts}")
    print(f"\nContext preview (first 1000 chars):")
    print(task.context[:1000])
    print(f"\n\nQuestion:\n{task.question}")
    
    # Test scoring
    print("\n\nScoring test:")
    perfect_score = calculate_oolong_score(task.expected_counts, task.expected_counts)
    print(f"Perfect match score: {perfect_score:.4f}")
    
    noisy_pred = {k: v + random.randint(-2, 2) for k, v in task.expected_counts.items()}
    noisy_score = calculate_oolong_score(noisy_pred, task.expected_counts)
    print(f"Noisy prediction score: {noisy_score:.4f}")
