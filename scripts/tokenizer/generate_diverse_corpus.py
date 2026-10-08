from __future__ import annotations

import itertools
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = PROJECT_ROOT / "data" / "tokenizer" / "corpus.txt"

# Comprehensive vocabulary pools to ensure >8192 distinct subword pieces emerge in BPE

PYTHON_KEYWORDS = [
    "False", "None", "True", "and", "as", "assert", "async", "await", "break",
    "class", "continue", "def", "del", "elif", "else", "except", "finally",
    "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
    "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
    "match", "case", "type",
]

PYTHON_BUILTINS = [
    "abs", "aiter", "all", "anext", "any", "ascii", "bin", "bool", "breakpoint",
    "bytearray", "bytes", "callable", "chr", "classmethod", "compile", "complex",
    "delattr", "dict", "dir", "divmod", "enumerate", "eval", "exec", "filter",
    "float", "format", "frozenset", "getattr", "globals", "hasattr", "hash",
    "help", "hex", "id", "input", "int", "isinstance", "issubclass", "iter",
    "len", "list", "locals", "map", "max", "memoryview", "min", "next",
    "object", "oct", "open", "ord", "pow", "print", "property", "range",
    "repr", "reversed", "round", "set", "setattr", "slice", "sorted",
    "staticmethod", "str", "sum", "super", "tuple", "type", "vars", "zip",
]

CPP_KEYWORDS = [
    "alignas", "alignof", "and", "and_eq", "asm", "atomic_cancel", "atomic_commit",
    "atomic_noexcept", "auto", "bitand", "bitor", "bool", "break", "case", "catch",
    "char", "char8_t", "char16_t", "char32_t", "class", "compl", "concept", "const",
    "consteval", "constexpr", "constinit", "const_cast", "continue", "co_await",
    "co_return", "co_yield", "decltype", "default", "delete", "do", "double",
    "dynamic_cast", "else", "enum", "explicit", "export", "extern", "false",
    "float", "for", "friend", "goto", "if", "inline", "int", "long", "mutable",
    "namespace", "new", "noexcept", "not", "not_eq", "nullptr", "operator", "or",
    "or_eq", "private", "protected", "public", "reflexpr", "register", "reinterpret_cast",
    "requires", "return", "short", "signed", "sizeof", "static", "static_assert",
    "static_cast", "struct", "switch", "synchronized", "template", "this",
    "thread_local", "throw", "true", "try", "typedef", "typeid", "typename",
    "union", "unsigned", "using", "virtual", "void", "volatile", "wchar_t",
    "while", "xor", "xor_eq", "std::vector", "std::string", "std::unique_ptr",
    "std::shared_ptr", "std::weak_ptr", "std::make_unique", "std::make_shared",
    "std::unordered_map", "std::unordered_set", "std::map", "std::set",
    "std::pair", "std::tuple", "std::optional", "std::variant", "std::any",
    "std::string_view", "std::span", "std::cout", "std::cin", "std::cerr",
    "std::endl", "std::move", "std::forward", "std::swap", "std::sort",
    "std::transform", "std::accumulate", "std::find", "std::max_element",
]

PROGRAMMING_CONCEPTS = [
    "polymorphism", "encapsulation", "inheritance", "abstraction", "concurrency",
    "parallelism", "asynchronous", "synchronization", "deadlock", "livelock",
    "mutex", "semaphore", "atomic", "race condition", "memory leak", "pointer",
    "reference", "dereference", "stack overflow", "heap fragmentation",
    "garbage collection", "reference counting", "smart pointer", "raii",
    "virtual method table", "dynamic dispatch", "compile time", "run time",
    "optimization", "profiling", "benchmarking", "vectorization", "simd",
    "cache locality", "branch prediction", "instruction pipeline", "inlining",
    "recursion", "tail call optimization", "memoization", "dynamic programming",
    "greedy algorithm", "divide and conquer", "backtracking", "branch and bound",
    "breadth first search", "depth first search", "topological sort",
    "shortest path", "minimum spanning tree", "strongly connected components",
    "bipartite graph", "maximum flow", "suffix tree", "suffix array",
    "segment tree", "fenwick tree", "binary indexed tree", "disjoint set union",
    "trie", "radix tree", "avl tree", "red black tree", "b tree", "b plus tree",
    "hash table", "hash map", "collision resolution", "open addressing",
    "linear probing", "quadratic probing", "double hashing", "bloom filter",
    "count min sketch", "hyperloglog", "consistent hashing", "lru cache",
    "lfu cache", "first in first out", "last in first out", "circular buffer",
]

TECHNICAL_TERMS = [
    "transformer", "attention mechanism", "self attention", "cross attention",
    "multi head attention", "query", "key", "value", "feed forward network",
    "swiglu", "gelu", "relu", "silu", "rmsnorm", "layer normalization",
    "rotary position embedding", "rope", "sinusoidal embedding", "causal mask",
    "autoregressive", "language model", "perplexity", "cross entropy loss",
    "gradient descent", "backpropagation", "adamw optimizer", "learning rate",
    "cosine decay", "warmup steps", "weight decay", "gradient clipping",
    "tensor", "dimension", "sequence length", "batch size", "vocab size",
    "hidden size", "intermediate size", "kv heads", "bpe", "sentencepiece",
    "tokenization", "subword", "embedding", "linear projection", "logits",
    "temperature", "top k sampling", "top p sampling", "greedy decoding",
]

CODE_SNIPPETS = [
    "def calculate_mean(values: list[float]) -> float:\n    return sum(values) / len(values) if values else 0.0",
    "def calculate_variance(values: list[float]) -> float:\n    m = calculate_mean(values)\n    return sum((x - m) ** 2 for x in values) / len(values) if values else 0.0",
    "def standard_deviation(values: list[float]) -> float:\n    return calculate_variance(values) ** 0.5",
    "def matrix_multiply(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:\n    rows_A, cols_A = len(A), len(A[0])\n    rows_B, cols_B = len(B), len(B[0])\n    assert cols_A == rows_B\n    C = [[0.0 for _ in range(cols_B)] for _ in range(rows_A)]\n    for i in range(rows_A):\n        for j in range(cols_B):\n            for k in range(cols_A):\n                C[i][j] += A[i][k] * B[k][j]\n    return C",
    "def transpose(matrix: list[list[float]]) -> list[list[float]]:\n    return [list(row) for row in zip(*matrix)]",
    "def binary_search(arr: list[int], target: int) -> int:\n    low, high = 0, len(arr) - 1\n    while low <= high:\n        mid = (low + high) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            low = mid + 1\n        else:\n            high = mid - 1\n    return -1",
    "def quick_sort(arr: list[int]) -> list[int]:\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    mid = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quick_sort(left) + mid + quick_sort(right)",
    "def merge_sort(arr: list[int]) -> list[int]:\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    return merge(left, right)",
    "def merge(left: list[int], right: list[int]) -> list[int]:\n    result = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            result.append(left[i])\n            i += 1\n        else:\n            result.append(right[j])\n            j += 1\n    result.extend(left[i:])\n    result.extend(right[j:])\n    return result",
    "def depth_first_search(graph: dict[str, list[str]], start: str, visited: set[str] | None = None) -> list[str]:\n    if visited is None:\n        visited = set()\n    visited.add(start)\n    order = [start]\n    for neighbor in graph.get(start, []):\n        if neighbor not in visited:\n            order.extend(depth_first_search(graph, neighbor, visited))\n    return order",
    "def breadth_first_search(graph: dict[str, list[str]], start: str) -> list[str]:\n    from collections import deque\n    visited = {start}\n    queue = deque([start])\n    order = []\n    while queue:\n        node = queue.popleft()\n        order.append(node)\n        for neighbor in graph.get(node, []):\n            if neighbor not in visited:\n                visited.add(neighbor)\n                queue.append(neighbor)\n    return order",
    "template <typename T>\nclass Node {\npublic:\n    T data;\n    std::unique_ptr<Node<T>> next;\n    explicit Node(T val) : data(std::move(val)), next(nullptr) {}\n};",
    "template <typename T>\nclass LinkedList {\nprivate:\n    std::unique_ptr<Node<T>> head;\npublic:\n    void push_front(T val) {\n        auto new_node = std::make_unique<Node<T>>(std::move(val));\n        new_node->next = std::move(head);\n        head = std::move(new_node);\n    }\n};",
    "template <typename T>\nT dot_product(const std::vector<T>& a, const std::vector<T>& b) {\n    assert(a.size() == b.size());\n    T sum = 0;\n    for (size_t i = 0; i < a.size(); ++i) {\n        sum += a[i] * b[i];\n    }\n    return sum;\n}",
    "std::vector<int> sieve_of_eratosthenes(int n) {\n    std::vector<bool> is_prime(n + 1, true);\n    is_prime[0] = is_prime[1] = false;\n    for (int p = 2; p * p <= n; ++p) {\n        if (is_prime[p]) {\n            for (int i = p * p; i <= n; i += p) {\n                is_prime[i] = false;\n            }\n        }\n    }\n    std::vector<int> primes;\n    for (int p = 2; p <= n; ++p) {\n        if (is_prime[p]) primes.push_back(p);\n    }\n    return primes;\n}",
    "class ThreadSafeCounter {\nprivate:\n    mutable std::mutex mtx;\n    int value = 0;\npublic:\n    void increment() {\n        std::lock_guard<std::mutex> lock(mtx);\n        ++value;\n    }\n    int get() const {\n        std::lock_guard<std::mutex> lock(mtx);\n        return value;\n    }\n};",
]


def generate_synthetic_code_corpus(num_lines: int = 15000) -> list[str]:
    """Generate high-diversity lines with real syntactic structure and rich vocabulary."""
    lines: list[str] = []
    rng = random.Random(42)

    # 1. Add literal base code snippets
    for snippet in CODE_SNIPPETS:
        for subline in snippet.split("\n"):
            if subline.strip():
                lines.append(subline.strip())

    # 2. Add dialogues with <user> and <assistant>
    for concept in PROGRAMMING_CONCEPTS:
        lines.append(f"<user> Explain {concept} in modern software architecture. <assistant> {concept.capitalize()} is fundamental in computer systems for robust abstraction, performance, and maintainability.")
        lines.append(f"<user> How do you implement {concept} in C++? <assistant> In C++, {concept} can be implemented using standard template library constructs, RAII patterns, and type traits.")
        lines.append(f"<user> How do you implement {concept} in Python? <assistant> In Python, {concept} is typically handled with idiomatic classes, generators, and standard library modules.")

    for term in TECHNICAL_TERMS:
        lines.append(f"<user> What role does {term} play in transformer models? <assistant> {term.capitalize()} determines how token representations are transformed and projected across multi-layer attention stacks.")
        lines.append(f"<user> Write a Python code snippet showing {term}. <assistant> In PyTorch, {term} is represented as a tensor operation or neural network module.")

    # 3. Add generated code lines with extensive combinatorial diversity
    var_names = [f"var_{name}_{idx}" for idx in range(1, 20) for name in ["ptr", "idx", "len", "buf", "acc", "temp", "val", "iter", "head", "tail", "node", "elem", "slot", "state", "delta"]]
    func_names = [f"compute_{verb}_{noun}" for verb in ["eval", "parse", "filter", "aggregate", "sanitize", "transform", "optimize", "dispatch", "encode", "decode", "serialize", "deserialize", "verify", "reconcile"] for noun in ["payload", "metadata", "stream", "buffer", "matrix", "tensor", "vector", "record", "header", "signature", "token", "sequence"]]
    types_cpp = ["int", "long long", "size_t", "double", "float", "bool", "char", "uint32_t", "int64_t", "std::string", "std::vector<int>", "std::vector<double>", "std::map<std::string, int>", "std::unordered_map<int, std::string>", "std::shared_ptr<Node>", "std::unique_ptr<Data>"]
    types_py = ["int", "float", "str", "bool", "bytes", "list[int]", "dict[str, Any]", "tuple[int, ...]", "set[str]", "Optional[int]", "Callable[[int], str]", "Sequence[float]"]

    operators = ["+", "-", "*", "/", "%", "==", "!=", "<=", ">=", "&&", "||", "&", "|", "^", "<<", ">>", "+=", "-=", "*=", "/="]

    for i in range(num_lines):
        choice = i % 8
        if choice == 0:
            fn = rng.choice(func_names)
            p1, p2 = rng.choice(var_names), rng.choice(var_names)
            t1, t2 = rng.choice(types_py), rng.choice(types_py)
            ret_t = rng.choice(types_py)
            lines.append(f"def {fn}({p1}: {t1}, {p2}: {t2}) -> {ret_t}:")
            lines.append(f"    # Ensure {rng.choice(PROGRAMMING_CONCEPTS)} constraints are satisfied")
            lines.append(f"    {p1}_processed = {p1} if {p1} is not None else {p2}")
            lines.append(f"    return {p1}_processed")

        elif choice == 1:
            fn = rng.choice(func_names)
            t = rng.choice(types_cpp)
            v1, v2 = rng.choice(var_names), rng.choice(var_names)
            op = rng.choice(operators)
            lines.append(f"{t} {fn}(const {t}& {v1}, const {t}& {v2}) {{")
            lines.append(f"    auto result = {v1} {op} {v2};")
            lines.append(f"    return result;")
            lines.append("}")

        elif choice == 2:
            cls_name = f"Service_{rng.choice(PROGRAMMING_CONCEPTS).replace(' ', '_').capitalize()}_{i % 100}"
            lines.append(f"class {cls_name}:")
            lines.append(f"    def __init__(self, capacity: int = {rng.randint(16, 4096)}) -> None:")
            lines.append(f"        self._capacity = capacity")
            lines.append(f"        self._items: dict[str, int] = {{}}")
            lines.append(f"        self._active: bool = True")

        elif choice == 3:
            struct_name = f"Config_{rng.choice(TECHNICAL_TERMS).replace(' ', '_').capitalize()}_{i % 100}"
            lines.append(f"struct {struct_name} {{")
            lines.append(f"    uint64_t id = 0x{rng.randint(0x1000, 0xFFFF):X};")
            lines.append(f"    double learning_rate = {rng.choice([1e-3, 3e-4, 1e-4, 5e-5])};")
            lines.append(f"    size_t batch_size = {rng.choice([1, 2, 4, 8, 16, 32, 64])};")
            lines.append("};")

        elif choice == 4:
            concept = rng.choice(PROGRAMMING_CONCEPTS)
            term = rng.choice(TECHNICAL_TERMS)
            lines.append(f"// Note: implementing {concept} with {term} guarantees O(N log N) asymptotic bound.")
            lines.append(f"static_assert(sizeof(uint64_t) == 8, \"Platform integer width requirement\");")

        elif choice == 5:
            tokens_chain = " ".join(rng.sample(PYTHON_KEYWORDS + PYTHON_BUILTINS + CPP_KEYWORDS, k=8))
            lines.append(f"# Keywords sequence: {tokens_chain}")

        elif choice == 6:
            var = rng.choice(var_names)
            hex_val = f"0x{rng.randint(0, 0xFFFFFF):06x}"
            lines.append(f"constexpr uint32_t {var}_mask = {hex_val};")
            lines.append(f"int {var}_shifted = ({var} & {var}_mask) >> {rng.randint(1, 16)};")

        else:
            p = rng.choice(PROGRAMMING_CONCEPTS)
            lines.append(f"<user> Write a complete test case for {p}. <assistant> Here is the test assertion verifying correctness of {p}:")
            lines.append(f"assert solution.{rng.choice(func_names)}({rng.randint(1, 100)}, {rng.randint(1, 100)}) is not None")

    return lines


def build_and_save_corpus() -> None:
    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = generate_synthetic_code_corpus(num_lines=18000)
    with CORPUS_PATH.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
    print(f"Generated {len(lines)} lines in {CORPUS_PATH}")


if __name__ == "__main__":
    build_and_save_corpus()
