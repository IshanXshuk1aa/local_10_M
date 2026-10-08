from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data" / "tokenizer" / "corpus.txt"

random.seed(42)

english = [
    "Machine learning systems process information by transforming input data into useful representations.",
    "A computer program consists of instructions executed by a processor.",
    "Artificial intelligence combines algorithms, data, optimization, and statistical methods.",
    "Software engineering requires design, testing, debugging, documentation, and maintenance.",
    "A transformer processes sequences by allowing tokens to interact with other tokens.",
    "Neural networks learn parameters by minimizing an objective function.",
    "Computer science studies computation, algorithms, data structures, operating systems, and networks.",
    "A database stores structured information and provides mechanisms for querying data.",
    "Distributed systems coordinate multiple computers communicating over a network.",
    "Operating systems manage processes, memory, files, devices, and system resources.",
]

math = [
    "For integers a and b, addition is commutative because a + b = b + a.",
    "The quadratic equation ax^2 + bx + c = 0 has solutions determined by its discriminant.",
    "The derivative describes the rate of change of a function.",
    "The integral represents accumulated quantity or area under a curve.",
    "A matrix is a rectangular collection of numbers arranged into rows and columns.",
    "The probability of an event is a value between 0 and 1.",
    "Binary search has complexity O(log n), while linear search has complexity O(n).",
    "The sum of the first n positive integers is n(n + 1) / 2.",
    "The Fibonacci sequence satisfies F(n) = F(n - 1) + F(n - 2).",
    "A vector can be represented as a sequence of numerical components.",
]

cs = [
    "Arrays provide contiguous storage and constant-time indexed access.",
    "A linked list consists of nodes connected through references or pointers.",
    "A stack follows the last-in-first-out principle.",
    "A queue follows the first-in-first-out principle.",
    "A hash table provides average constant-time lookup using a hash function.",
    "A binary tree has nodes with at most two children.",
    "Graphs consist of vertices connected by edges.",
    "Depth-first search explores a graph by following one path before backtracking.",
    "Breadth-first search explores vertices level by level.",
    "Dynamic programming reuses solutions to overlapping subproblems.",
]

python_code = [
    "def add(a, b): return a + b",
    "def multiply(a, b): return a * b",
    "def factorial(n): return 1 if n <= 1 else n * factorial(n - 1)",
    "def fibonacci(n): return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
    "for i in range(10): print(i)",
    "while left <= right: mid = (left + right) // 2",
    "if value > maximum: maximum = value",
    "items = [x * 2 for x in values]",
    "result = sorted(numbers, reverse=True)",
    "total = sum(values)",
]

cpp = [
    "#include <iostream>",
    "#include <vector>",
    "#include <algorithm>",
    "using namespace std;",
    "vector<int> nums;",
    "sort(nums.begin(), nums.end());",
    "int left = 0, right = n - 1;",
    "while (left < right) { left++; }",
    "cout << result << endl;",
    "return 0;",
]

agent = [
    "<user> Calculate the factorial of 10. <assistant> The answer is 3628800.",
    "<user> Explain binary search. <assistant> Binary search repeatedly divides the search interval in half.",
    "<user> Write Python code. <assistant> I will provide a Python implementation.",
    "<tool> calculator <tool_result> 42 </tool_result>",
    "<tool> python <tool_result> execution completed </tool_result>",
    "<user> What is a transformer? <assistant> A transformer is a neural architecture designed to process sequences.",
]

symbols = [
    "x + y = z",
    "a * b = c",
    "f(x) = x^2 + 2x + 1",
    "O(n)",
    "O(log n)",
    "O(n^2)",
    "x >= 0",
    "a != b",
    "value <= maximum",
    "[1, 2, 3, 4, 5]",
    "{key: value}",
    "(input_ids, labels)",
    "learning_rate=0.0001",
    "batch_size=32",
    "sequence_length=512",
]

categories = [
    english,
    math,
    cs,
    python_code,
    cpp,
    agent,
    symbols,
]

prefixes = [
    "",
    "Example: ",
    "In computer science, ",
    "During training, ",
    "Consider the following: ",
    "A useful observation is that ",
]

suffixes = [
    "",
    ".",
    " This is important for understanding computation.",
    " This concept is commonly used in software engineering.",
    " The same principle appears in machine learning systems.",
]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

lines = []

for _ in range(150000):
    category = random.choice(categories)
    line = random.choice(category)

    prefix = random.choice(prefixes)
    suffix = random.choice(suffixes)

    lines.append(prefix + line + suffix)

for n in range(10000):
    lines.append(f"The value {n} is used in a computational example.")

OUTPUT.write_text(
    "\n".join(lines),
    encoding="utf-8",
)

size = OUTPUT.stat().st_size

print("=" * 60)
print("PS10M development corpus generated")
print("=" * 60)
print(f"Path  : {OUTPUT}")
print(f"Lines : {len(lines):,}")
print(f"Size  : {size:,} bytes")
print(f"Size  : {size / (1024 * 1024):.2f} MB")
print("=" * 60)
