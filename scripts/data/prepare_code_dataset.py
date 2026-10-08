from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from clean_code_dataset import clean_dataset_file
from split_code_dataset import split_dataset


def get_initial_code_samples() -> list[dict[str, Any]]:
    """Curate a diverse initial corpus of Python and C++ code examples."""
    samples: list[dict[str, Any]] = [
        # --- Python Functions & Algorithms ---
        {
            "prompt": "Write a Python function to compute the greatest common divisor (GCD) using Euclid's algorithm.",
            "completion": "def gcd(a: int, b: int) -> int:\n    while b != 0:\n        a, b = b, a % b\n    return a",
        },
        {
            "prompt": "Write a Python function to perform binary search on a sorted list.",
            "completion": (
                "def binary_search(arr: list[int], target: int) -> int:\n"
                "    left, right = 0, len(arr) - 1\n"
                "    while left <= right:\n"
                "        mid = (left + right) // 2\n"
                "        if arr[mid] == target:\n"
                "            return mid\n"
                "        elif arr[mid] < target:\n"
                "            left = mid + 1\n"
                "        else:\n"
                "            right = mid - 1\n"
                "    return -1"
            ),
        },
        {
            "prompt": "Write a Python function that checks if a string is a palindrome.",
            "completion": (
                "def is_palindrome(s: str) -> bool:\n"
                "    cleaned = ''.join(c.lower() for c in s if c.isalnum())\n"
                "    return cleaned == cleaned[::-1]"
            ),
        },
        {
            "prompt": "Write a Python function to check whether an integer is prime.",
            "completion": (
                "def is_prime(n: int) -> bool:\n"
                "    if n < 2:\n"
                "        return False\n"
                "    for i in range(2, int(n**0.5) + 1):\n"
                "        if n % i == 0:\n"
                "            return False\n"
                "    return True"
            ),
        },
        {
            "prompt": "Write a Python function implementing quicksort.",
            "completion": (
                "def quicksort(arr: list[int]) -> list[int]:\n"
                "    if len(arr) <= 1:\n"
                "        return arr\n"
                "    pivot = arr[len(arr) // 2]\n"
                "    left = [x for x in arr if x < pivot]\n"
                "    middle = [x for x in arr if x == pivot]\n"
                "    right = [x for x in arr if x > pivot]\n"
                "    return quicksort(left) + middle + quicksort(right)"
            ),
        },
        {
            "prompt": "Write a Python function to flatten a nested list of integers.",
            "completion": (
                "def flatten(nested: list) -> list:\n"
                "    result = []\n"
                "    for item in nested:\n"
                "        if isinstance(item, list):\n"
                "            result.extend(flatten(item))\n"
                "        else:\n"
                "            result.append(item)\n"
                "    return result"
            ),
        },
        {
            "prompt": "Write a Python function to find the nth Fibonacci number using dynamic programming.",
            "completion": (
                "def fibonacci(n: int) -> int:\n"
                "    if n < 0:\n"
                "        raise ValueError('n must be non-negative')\n"
                "    if n <= 1:\n"
                "        return n\n"
                "    a, b = 0, 1\n"
                "    for _ in range(2, n + 1):\n"
                "        a, b = b, a + b\n"
                "    return b"
            ),
        },
        {
            "prompt": "Write a Python decorator that measures execution time of a function.",
            "completion": (
                "import time\n"
                "from functools import wraps\n\n"
                "def timer_decorator(func):\n"
                "    @wraps(func)\n"
                "    def wrapper(*args, **kwargs):\n"
                "        start = time.perf_counter()\n"
                "        result = func(*args, **kwargs)\n"
                "        elapsed = time.perf_counter() - start\n"
                "        print(f'{func.__name__} took {elapsed:.6f}s')\n"
                "        return result\n"
                "    return wrapper"
            ),
        },
        # --- Python Data Structures & Classes ---
        {
            "prompt": "Write a Python class implementing a MinStack with O(1) push, pop, and get_min.",
            "completion": (
                "class MinStack:\n"
                "    def __init__(self) -> None:\n"
                "        self.stack: list[int] = []\n"
                "        self.min_stack: list[int] = []\n\n"
                "    def push(self, val: int) -> None:\n"
                "        self.stack.append(val)\n"
                "        if not self.min_stack or val <= self.min_stack[-1]:\n"
                "            self.min_stack.append(val)\n\n"
                "    def pop(self) -> int:\n"
                "        if not self.stack:\n"
                "            raise IndexError('pop from empty stack')\n"
                "        val = self.stack.pop()\n"
                "        if val == self.min_stack[-1]:\n"
                "            self.min_stack.pop()\n"
                "        return val\n\n"
                "    def get_min(self) -> int:\n"
                "        if not self.min_stack:\n"
                "            raise IndexError('stack is empty')\n"
                "        return self.min_stack[-1]"
            ),
        },
        {
            "text": (
                "class LRUCache:\n"
                "    def __init__(self, capacity: int):\n"
                "        self.capacity = capacity\n"
                "        self.cache: dict[int, int] = {}\n\n"
                "    def get(self, key: int) -> int:\n"
                "        if key not in self.cache:\n"
                "            return -1\n"
                "        val = self.cache.pop(key)\n"
                "        self.cache[key] = val\n"
                "        return val\n\n"
                "    def put(self, key: int, value: int) -> None:\n"
                "        if key in self.cache:\n"
                "            self.cache.pop(key)\n"
                "        elif len(self.cache) >= self.capacity:\n"
                "            oldest = next(iter(self.cache))\n"
                "            del self.cache[oldest]\n"
                "        self.cache[key] = value"
            ),
        },
        # --- C++ Functions & Algorithms ---
        {
            "prompt": "Write a C++ function to check if a number is prime.",
            "completion": (
                "#include <cmath>\n\n"
                "bool is_prime(long long n) {\n"
                "    if (n < 2) return false;\n"
                "    long long limit = static_cast<long long>(std::sqrt(n));\n"
                "    for (long long i = 2; i <= limit; ++i) {\n"
                "        if (n % i == 0) return false;\n"
                "    }\n"
                "    return true;\n"
                "}"
            ),
        },
        {
            "prompt": "Write a C++ function that reverses a std::vector<int> in place.",
            "completion": (
                "#include <vector>\n"
                "#include <utility>\n\n"
                "void reverse_vector(std::vector<int>& vec) {\n"
                "    if (vec.empty()) return;\n"
                "    size_t left = 0;\n"
                "    size_t right = vec.size() - 1;\n"
                "    while (left < right) {\n"
                "        std::swap(vec[left], vec[right]);\n"
                "        ++left;\n"
                "        --right;\n"
                "    }\n"
                "}"
            ),
        },
        {
            "prompt": "Write a C++ template function to calculate the dot product of two vectors.",
            "completion": (
                "#include <vector>\n"
                "#include <numeric>\n"
                "#include <stdexcept>\n\n"
                "template <typename T>\n"
                "T dot_product(const std::vector<T>& a, const std::vector<T>& b) {\n"
                "    if (a.size() != b.size()) {\n"
                "        throw std::invalid_argument(\"Vectors must have the same dimension.\");\n"
                "    }\n"
                "    T sum = 0;\n"
                "    for (size_t i = 0; i < a.size(); ++i) {\n"
                "        sum += a[i] * b[i];\n"
                "    }\n"
                "    return sum;\n"
                "}"
            ),
        },
        {
            "prompt": "Write a C++ function to perform binary search on a sorted std::vector.",
            "completion": (
                "#include <vector>\n\n"
                "int binary_search(const std::vector<int>& arr, int target) {\n"
                "    int left = 0;\n"
                "    int right = static_cast<int>(arr.size()) - 1;\n"
                "    while (left <= right) {\n"
                "        int mid = left + (right - left) / 2;\n"
                "        if (arr[mid] == target) {\n"
                "            return mid;\n"
                "        } else if (arr[mid] < target) {\n"
                "            left = mid + 1;\n"
                "        } else {\n"
                "            right = mid - 1;\n"
                "        }\n"
                "    }\n"
                "    return -1;\n"
                "}"
            ),
        },
        {
            "text": (
                "#include <iostream>\n"
                "#include <string>\n"
                "#include <algorithm>\n\n"
                "bool is_palindrome(const std::string& str) {\n"
                "    int left = 0;\n"
                "    int right = static_cast<int>(str.length()) - 1;\n"
                "    while (left < right) {\n"
                "        if (str[left] != str[right]) {\n"
                "            return false;\n"
                "        }\n"
                "        ++left;\n"
                "        --right;\n"
                "    }\n"
                "    return true;\n"
                "}"
            ),
        },
        {
            "text": (
                "#include <vector>\n"
                "#include <iostream>\n\n"
                "template <typename T>\n"
                "class SimpleStack {\n"
                "private:\n"
                "    std::vector<T> elements;\n"
                "public:\n"
                "    void push(const T& item) {\n"
                "        elements.push_back(item);\n"
                "    }\n"
                "    void pop() {\n"
                "        if (!elements.empty()) elements.pop_back();\n"
                "    }\n"
                "    T top() const {\n"
                "        return elements.back();\n"
                "    }\n"
                "    bool empty() const {\n"
                "        return elements.empty();\n"
                "    }\n"
                "    size_t size() const {\n"
                "        return elements.size();\n"
                "    }\n"
                "};"
            ),
        },
        {
            "prompt": "Write a Python function that solves the two-sum problem using a hash map.",
            "completion": (
                "def two_sum(nums: list[int], target: int) -> list[int]:\n"
                "    seen: dict[int, int] = {}\n"
                "    for idx, num in enumerate(nums):\n"
                "        complement = target - num\n"
                "        if complement in seen:\n"
                "            return [seen[complement], idx]\n"
                "        seen[num] = idx\n"
                "    return []"
            ),
        },
        {
            "prompt": "Write a C++ implementation of Euclid's algorithm for GCD.",
            "completion": (
                "long long gcd(long long a, long long b) {\n"
                "    while (b != 0) {\n"
                "        long long temp = b;\n"
                "        b = a % b;\n"
                "        a = temp;\n"
                "    }\n"
                "    return a;\n"
                "}"
            ),
        },
        {
            "prompt": "Write a Python context manager for managing a temporary file.",
            "completion": (
                "import os\n"
                "from contextlib import contextmanager\n\n"
                "@contextmanager\n"
                "def temporary_file(filepath: str):\n"
                "    try:\n"
                "        with open(filepath, 'w') as f:\n"
                "            yield f\n"
                "    finally:\n"
                "        if os.path.exists(filepath):\n"
                "            os.remove(filepath)"
            ),
        },
        {
            "prompt": "Write a C++ function to count word frequencies in a string.",
            "completion": (
                "#include <string>\n"
                "#include <sstream>\n"
                "#include <unordered_map>\n\n"
                "std::unordered_map<std::string, int> count_words(const std::string& text) {\n"
                "    std::unordered_map<std::string, int> freq;\n"
                "    std::istringstream stream(text);\n"
                "    std::string word;\n"
                "    while (stream >> word) {\n"
                "        freq[word]++;\n"
                "    }\n"
                "    return freq;\n"
                "}"
            ),
        },
    ]
    return samples


def prepare_pipeline(base_dir: Path) -> dict[str, Any]:
    raw_dir = base_dir / "raw"
    processed_dir = base_dir / "processed"
    splits_dir = base_dir / "splits"

    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    raw_file = raw_dir / "raw_code.jsonl"
    cleaned_file = processed_dir / "cleaned_code.jsonl"

    samples = get_initial_code_samples()
    with raw_file.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    clean_stats = clean_dataset_file(raw_file, cleaned_file)
    split_counts = split_dataset(
        input_path=cleaned_file,
        output_dir=splits_dir,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
    )

    return {
        "raw_samples": len(samples),
        "clean_stats": clean_stats,
        "split_counts": split_counts,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    code_data_dir = project_root / "data" / "code"

    results = prepare_pipeline(code_data_dir)
    print("Dataset preparation complete:")
    print(f"  Raw samples generated: {results['raw_samples']}")
    print(f"  Cleaned: {results['clean_stats']['cleaned']}")
    print(f"  Splits: {results['split_counts']}")


if __name__ == "__main__":
    main()
