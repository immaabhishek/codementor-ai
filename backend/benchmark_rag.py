
from rag_store import RAGEngine


BENCHMARK_CASES = [
    {
        "name": "Nested loop duplicate search",
        "language": "cpp",
        "query": """
        Find duplicate elements using nested loops.
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                if (arr[i] == arr[j]) return true;
            }
        }
        """,
        "expected_ids": ["dsa_001"]
    },
    {
        "name": "Two pointers palindrome",
        "language": "cpp",
        "query": "Use two pointers left and right to check whether a string is a palindrome.",
        "expected_ids": ["dsa_002"]
    },
    {
        "name": "Binary search",
        "language": "cpp",
        "query": "Implement binary search on a sorted array using low high and mid pointers.",
        "expected_ids": ["dsa_003"]
    },
    {
        "name": "Sliding window",
        "language": "cpp",
        "query": "Find the maximum sum of a contiguous subarray using a sliding window of fixed size.",
        "expected_ids": ["dsa_004"]
    },
    {
        "name": "Hash map frequency counting",
        "language": "cpp",
        "query": "Use unordered_map to calculate element frequency and count duplicate occurrences.",
        "expected_ids": ["dsa_005"]
    },
    {
        "name": "C++ vector pass by value",
        "language": "cpp",
        "query": "void process(vector<int> values) copies the vector. Use const auto& in range based loops.",
        "expected_ids": ["lang_cpp_001"]
    },
    {
        "name": "C++ signed integer overflow",
        "language": "cpp",
        "query": "C++ int max signed integer overflow during arithmetic operations and prices[j] - prices[i].",
        "expected_ids": ["lang_cpp_002"]
    },
    {
        "name": "Pythonic iteration",
        "language": "python",
        "query": "Improve Python loop performance. Instead of for i in range(len(items)), use enumerate or direct iteration.",
        "expected_ids": ["lang_py_001"]
    },
    {
        "name": "JavaScript equality and scope",
        "language": "javascript",
        "query": "JavaScript loose equality == and var scope can cause unexpected behavior. Prefer strict equality and const or let.",
        "expected_ids": ["lang_js_001"]
    },
    {
        "name": "Java object equality and bounds",
        "language": "java",
        "query": "Java String comparison using == string instead of equals and ArrayList index out of bounds when exceeding list size.",
        "expected_ids": ["lang_java_001"]
    },
    {
        "name": "Unsafe C strings and input",
        "language": "c",
        "query": """
        In C, gets(buffer) and strcpy(buffer, source) are unsafe.
        scanf("%s", input) allows unbounded string input and can
        cause buffer overflow and array out of bounds in a char buffer.
        """,
        "expected_ids": ["lang_c_001", "lang_c_002", "lang_c_003"]
    },
    {
        "name": "Safe C string input",
        "language": "c",
        "query": "In C, use fgets(buffer, sizeof(buffer), stdin) for safe bounded string input and validate input.",
        "expected_ids": ["lang_c_004"]
    },
    {
        "name": "Python dynamic code execution",
        "language": "python",
        "query": "Calling eval(user_input) or exec(user_input) allows unsafe dynamic code execution.",
        "expected_ids": ["lang_py_002"]
    },
    {
        "name": "Python shell command execution",
        "language": "python",
        "query": "subprocess.run(command, shell=True) and os.system(user_input) can cause command injection.",
        "expected_ids": ["lang_py_003"]
    },
    {
        "name": "Off by one loop bounds",
        "language": "cpp",
        "query": "Off-by-one error: for (int i = 0; i <= length; i++) causes index out of range.",
        "expected_ids": ["bug_001"]
    },
    {
        "name": "Mutation inside loops",
        "language": "cpp",
        "query": "Removing an element while iterating causes mutation. i++ inside loop can skip elements.",
        "expected_ids": ["bug_002"]
    },
    {
        "name": "Missing recursion base case",
        "language": "cpp",
        "query": "A recursive call without a base case can cause infinite recursion and stack overflow.",
        "expected_ids": ["bug_003"]
    },
    {
        "name": "Null pointer and empty access",
        "language": "cpp",
        "query": "Dereference nullptr without an empty check can cause pointer dereference errors.",
        "expected_ids": ["bug_004"]
    }
]


def main():
    engine = RAGEngine()

    print("\nInitializing RAG engine...")
    engine.build_or_load_index()

    if not engine.documents:
        raise SystemExit("ERROR: No knowledge base documents loaded.")

    document_ids = {
        str(doc.get("id", ""))
        for doc in engine.documents
    }

    expected_ids = {
        doc_id
        for case in BENCHMARK_CASES
        for doc_id in case["expected_ids"]
    }

    missing_ids = expected_ids - document_ids

    if missing_ids:
        raise SystemExit(
            f"ERROR: Expected document IDs not found: {sorted(missing_ids)}"
        )

    if engine.client and engine.vectors:
        mode = "Semantic + lexical"
        if engine.chroma_available and engine.collection:
            mode = "ChromaDB + semantic + lexical"
        else:
            mode = "NumPy + semantic + lexical"
    else:
        mode = "Lexical fallback"

    print(f"Loaded documents: {len(engine.documents)}")
    print(f"Search mode: {mode}")
    print(f"Benchmark queries: {len(BENCHMARK_CASES)}")

    hit_count = 0
    recall_values = []
    reciprocal_ranks = []
    failed_queries = []

    print("\n" + "=" * 75)
    print("CODEMENTOR AI - RAG RETRIEVAL BENCHMARK")
    print("=" * 75)

    for case in BENCHMARK_CASES:
        try:
            results = engine.query_rag(
                case["query"],
                language=case["language"],
                top_k=3
            )
        except Exception as error:
            results = []
            failed_queries.append((case["name"], str(error)))

        retrieved_ids = [
            str(doc.get("id", ""))
            for doc in results
        ]

        expected = set(case["expected_ids"])
        retrieved = set(retrieved_ids)

        relevant_found = expected.intersection(retrieved)
        recall = len(relevant_found) / len(expected)

        relevant_ranks = [
            index + 1
            for index, doc_id in enumerate(retrieved_ids)
            if doc_id in expected
        ]

        reciprocal_rank = (
            1 / min(relevant_ranks)
            if relevant_ranks
            else 0.0
        )

        if relevant_found:
            hit_count += 1

        recall_values.append(recall)
        reciprocal_ranks.append(reciprocal_rank)

        status = "PASS" if relevant_found else "MISS"

        print(f"\n[{status}] {case['name']}")
        print(f"Expected:  {', '.join(case['expected_ids'])}")
        print(f"Retrieved: {', '.join(retrieved_ids) if retrieved_ids else 'None'}")
        print(f"Recall@3:  {recall:.2f}")

    total_queries = len(BENCHMARK_CASES)

    hit_rate = hit_count / total_queries
    mean_recall = sum(recall_values) / total_queries
    mrr = sum(reciprocal_ranks) / total_queries

    print("\n" + "=" * 75)
    print("FINAL BENCHMARK RESULTS")
    print("=" * 75)

    print(f"Total queries:       {total_queries}")
    print(f"Successful queries:  {hit_count}")
    print(f"Missed queries:      {total_queries - hit_count}")
    print(f"Hit Rate@3:          {hit_rate:.2%}")
    print(f"Macro Recall@3:      {mean_recall:.2%}")
    print(f"MRR@3:               {mrr:.4f}")

    if failed_queries:
        print("\nQUERY ERRORS:")
        for name, error in failed_queries:
            print(f"{name}: {error}")

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()
