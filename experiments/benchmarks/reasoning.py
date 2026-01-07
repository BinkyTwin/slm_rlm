"""Benchmark: Multi-Step Reasoning Tasks

Inspired by RLM trajectory patterns from the paper.
These tasks require decomposition and multiple computation steps.
"""

from typing import Optional


# Reasoning tasks designed to benefit from RLM's recursive approach
REASONING_TASKS = [
    # Level 1: Basic computation requiring multiple steps
    {
        "name": "prime_sum",
        "prompt": """Calculate the sum of the first 50 prime numbers.

Show your work step by step:
1. List all prime numbers
2. Calculate the sum
3. Verify your answer

Return the final sum as a number.""",
        "difficulty": 1,
        "expected_type": "number",
        "requires_recursion": False,
        "expected_answer": 5117,  # Sum of first 50 primes
    },
    {
        "name": "fibonacci_analysis",
        "prompt": """Generate the first 30 Fibonacci numbers.
Then:
1. Calculate the sum of all these numbers
2. Find which of these are also prime numbers
3. Calculate the golden ratio approximation using the last two numbers (F30/F29)

Return a JSON object with:
- "sum": total sum
- "primes": list of Fibonacci numbers that are prime
- "golden_ratio": the approximation""",
        "difficulty": 2,
        "expected_type": "dict",
        "requires_recursion": True,
    },
    
    # Level 2: Data transformation requiring iteration
    {
        "name": "word_frequency",
        "prompt": """Analyze the following famous passage:

"To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune, Or to take arms against a sea of troubles,
And by opposing end them. To die: to sleep; No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks That flesh is heir to, 'tis a consummation
Devoutly to be wish'd. To die, to sleep; To sleep: perchance to dream: ay, there's the rub;
For in that sleep of death what dreams may come When we have shuffled off this mortal coil,
Must give us pause: there's the respect That makes calamity of so long life."

Perform analysis:
1. Count word frequencies (top 10 words, case-insensitive, excluding punctuation)
2. Count unique words
3. Calculate average word length
4. Identify the longest word

Return a JSON object with these results.""",
        "difficulty": 2,
        "expected_type": "dict",
        "requires_recursion": True,
    },
    
    # Level 3: Mathematical reasoning with verification
    {
        "name": "perfect_numbers",
        "prompt": """A perfect number is a positive integer that equals the sum of its proper divisors
(all divisors except itself).

For example: 6 = 1 + 2 + 3

Task:
1. Find ALL perfect numbers less than 10,000
2. For each one, show the divisors that sum to it
3. List them in order

Return a JSON object with:
- "perfect_numbers": list of perfect numbers found
- "verification": dict mapping each perfect number to its divisors""",
        "difficulty": 3,
        "expected_type": "dict",
        "requires_recursion": True,
        "hint": "There are exactly 4 perfect numbers under 10,000",
    },
    
    # Level 3: Classic recursion problem
    {
        "name": "hanoi_towers",
        "prompt": """Solve the Tower of Hanoi puzzle for 5 disks.

Rules:
- Move disks from peg A to peg C
- Only one disk can be moved at a time
- A larger disk cannot be placed on a smaller disk
- Use peg B as auxiliary

Task:
1. List all moves in order (format: "Move disk X from A to C")
2. Count total number of moves
3. Verify the count equals 2^n - 1 where n=5

Return a JSON object with:
- "moves": list of move descriptions
- "total_moves": count
- "formula_check": boolean (true if count = 2^5 - 1 = 31)""",
        "difficulty": 3,
        "expected_type": "dict",
        "requires_recursion": True,
    },
    
    # Level 4: Complex multi-step with data generation
    {
        "name": "statistical_analysis",
        "prompt": """Generate a dataset and perform statistical analysis.

Step 1: Generate 100 random integers between 1 and 1000
(Use a consistent method - e.g., linear congruential generator with seed 42)

Step 2: Calculate:
- Mean
- Median
- Mode (most frequent value, or "none" if no repeats)
- Standard deviation
- Minimum and maximum
- Range (max - min)

Step 3: Find:
- How many numbers are above the mean
- The 5 largest values
- The 5 smallest values

Return all results as a structured JSON object.""",
        "difficulty": 4,
        "expected_type": "dict",
        "requires_recursion": True,
    },
    
    # Level 4: Algorithmic with deep computation
    {
        "name": "matrix_determinant",
        "prompt": """Calculate the determinant of this 4x4 matrix using cofactor expansion:

[
  [2, 5, 3, 1],
  [4, 1, 7, 3],
  [6, 2, 9, 5],
  [8, 4, 6, 2]
]

Show your work:
1. Choose a row/column for expansion
2. Calculate each 3x3 minor determinant
3. Apply the cofactor formula: det = sum(a_ij * C_ij)
4. Give the final answer

Return a JSON object with:
- "determinant": the final value
- "method": description of approach used
- "intermediate_steps": key calculations""",
        "difficulty": 4,
        "expected_type": "dict",
        "requires_recursion": True,
    },
]


# Task groups for different experiment scopes
REASONING_TASKS_QUICK = [
    task for task in REASONING_TASKS if task["difficulty"] == 1
]

REASONING_TASKS_MEDIUM = [
    task for task in REASONING_TASKS if task["difficulty"] <= 2
]

REASONING_TASKS_FULL = REASONING_TASKS

REASONING_TASKS_HARD = [
    task for task in REASONING_TASKS if task["difficulty"] >= 3
]


def get_tasks_by_difficulty(min_difficulty: int = 1, max_difficulty: int = 4) -> list:
    """Get tasks filtered by difficulty range."""
    return [
        task for task in REASONING_TASKS
        if min_difficulty <= task["difficulty"] <= max_difficulty
    ]


if __name__ == "__main__":
    print("Available reasoning tasks:")
    print("=" * 60)
    for task in REASONING_TASKS:
        print(f"\n📋 {task['name']} (Difficulty: {task['difficulty']})")
        print(f"   Type: {task['expected_type']}")
        print(f"   Recursion recommended: {task.get('requires_recursion', False)}")
    
    print(f"\n\nTotal tasks: {len(REASONING_TASKS)}")
    print(f"Quick (difficulty 1): {len(REASONING_TASKS_QUICK)}")
    print(f"Medium (difficulty 1-2): {len(REASONING_TASKS_MEDIUM)}")
    print(f"Hard (difficulty 3-4): {len(REASONING_TASKS_HARD)}")
