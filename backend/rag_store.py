
import json
import os
import re
import hashlib
import numpy as np
from dotenv import load_dotenv
from google import genai

load_dotenv()

KNOWLEDGE_BASE_DIR = os.path.join(os.path.dirname(__file__), "knowledge_base")
CACHE_FILE = os.path.join(KNOWLEDGE_BASE_DIR, "vector_index.json")

STOP_WORDS = {
    "int", "void", "char", "float", "double", "long", "short",
    "return", "include", "define", "main", "printf", "scanf",
    "const", "static", "struct", "if", "else", "for", "while",
    "do", "switch", "case", "break", "continue", "true", "false",
    "std", "using", "namespace"
}


def cosine_similarity(vec_a, vec_b):
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


class RAGEngine:
    def __init__(self):
        self.documents = []
        self.vectors = []
        self.initialized = False
        self.client = None

        api_key = os.getenv("GEMINI_API_KEY")

        if api_key:
            try:
                self.client = genai.Client(api_key=api_key)
            except Exception as e:
                print("RAG Client init error:", e)

    def load_knowledge_base(self):
        self.documents = []

        files = [
            "dsa_patterns.json",
            "language_guidelines.json",
            "bug_antipatterns.json"
        ]

        for fname in files:
            fpath = os.path.join(KNOWLEDGE_BASE_DIR, fname)

            if os.path.exists(fpath):
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        items = json.load(f)

                    if isinstance(items, list):
                        self.documents.extend(items)

                except Exception as e:
                    print(f"Error loading {fname}:", e)

        print(f"RAG Engine loaded {len(self.documents)} knowledge base documents.")

    def _get_doc_text(self, doc):
        parts = [
            doc.get("title", ""),
            doc.get("pattern_description", ""),
            " ".join(doc.get("common_triggers", [])),
            doc.get("rule", ""),
            doc.get("recommendation", "")
        ]

        return " ".join(str(p) for p in parts if p).strip()

    def _get_fingerprint(self):
        documents_json = json.dumps(
            self.documents,
            sort_keys=True,
            ensure_ascii=False
        )

        return hashlib.sha256(
            documents_json.encode("utf-8")
        ).hexdigest()

    def build_or_load_index(self):
        self.load_knowledge_base()

        fingerprint = self._get_fingerprint()

        if os.path.exists(CACHE_FILE):
            try:
                with open(CACHE_FILE, "r", encoding="utf-8") as f:
                    cache_data = json.load(f)

                cached_vectors = cache_data.get("vectors", [])

                if (
                    cache_data.get("fingerprint") == fingerprint
                    and len(cached_vectors) == len(self.documents)
                ):
                    self.vectors = cached_vectors
                    self.initialized = True
                    print("Loaded valid RAG vector index from cache.")
                    return

                print("Knowledge base changed. Rebuilding RAG index.")

            except Exception as e:
                print("Cache load failed:", e)

        self.vectors = []

        if self.client and self.documents:
            try:
                embeddings = []

                for doc in self.documents:
                    response = self.client.models.embed_content(
                        model="gemini-embedding-001",
                        contents=self._get_doc_text(doc)
                    )

                    embeddings.append(response.embeddings[0].values)

                self.vectors = embeddings

                with open(CACHE_FILE, "w", encoding="utf-8") as f:
                    json.dump({
                        "fingerprint": fingerprint,
                        "documents": self.documents,
                        "vectors": self.vectors
                    }, f)

                print("Successfully generated RAG embeddings.")

            except Exception as e:
                self.vectors = []
                print("Embedding generation failed. Using lexical search:", e)

        self.initialized = True

    def _prepare_query(self, text):
        text = re.sub(r"(?m)^\s*#.*$", " ", text)
        text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
        text = re.sub(r"//.*", " ", text)
        return text.lower()

    def _tokenize(self, text):
        words = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text.lower())

        return {
            word for word in words
            if len(word) > 1 and word not in STOP_WORDS
        }

    def _has_cpp_vector_guideline_signal(self, query):
        pass_by_value = re.search(
            r"(?:std::)?vector\s*<[^;{}()]*>\s+\w+\s*(?=[,)])",
            query
        )

        range_based_loop = re.search(
            r"for\s*\(\s*(?:const\s+)?(?:auto|[\w:<>]+)\s*&?\s+\w+\s*:",
            query
        )

        return bool(pass_by_value or range_based_loop)

    def _has_dsa_pattern_signal(self, doc_id, query):
        if doc_id == "dsa_001":
            nested_loops = len(re.findall(r"\bfor\s*\(", query)) >= 2
            nested_while = len(re.findall(r"\bwhile\s*\(", query)) >= 2
            search_operation = bool(
                re.search(r"\b(search|find|target|duplicate|pair)\b", query)
            )
            return (nested_loops or nested_while) and search_operation

        if doc_id == "dsa_002":
            explicit_terms = bool(
                re.search(r"\b(two pointers|left pointer|right pointer)\b", query)
            )
            pointer_variables = bool(
                re.search(r"\b(left|right)\b", query)
                and re.search(r"\b(while|for)\s*\(", query)
            )
            opposite_ends = bool(
                re.search(r"\b(left|l)\s*<\s*(right|r)\b", query)
                or re.search(r"\b(right|r)\s*>\s*(left|l)\b", query)
            )
            return explicit_terms or (pointer_variables and opposite_ends)

        if doc_id == "dsa_003":
            binary_search_terms = bool(
                re.search(
                    r"\b(binary search|lower_bound|upper_bound|"
                    r"midpoint|binary_search)\b",
                    query
                )
            )
            search_bounds = bool(
                re.search(r"\b(low|high|left|right)\b", query)
                and re.search(r"\b(mid|middle)\b", query)
                and re.search(r"\b(while|for)\s*\(", query)
            )
            return binary_search_terms or search_bounds

        if doc_id == "dsa_004":
            explicit_window = bool(
                re.search(r"\b(sliding window|window size|window_sum)\b", query)
            )
            window_variables = bool(
                re.search(r"\b(window|window_sum|window_size)\b", query)
            )
            subarray_or_substring = bool(
                re.search(r"\b(subarray|substring)\b", query)
            )
            two_indices = bool(
                re.search(r"\b(left|start)\b", query)
                and re.search(r"\b(right|end)\b", query)
            )
            return explicit_window or (
                (window_variables or subarray_or_substring)
                and two_indices
            )

        if doc_id == "dsa_005":
            hash_map_usage = bool(
                re.search(
                    r"\b(unordered_map|unordered_set|hashmap|hash_map|"
                    r"map|set|frequency|freq|count)\b",
                    query
                )
            )
            frequency_task = bool(
                re.search(
                    r"\b(frequency|frequencies|anagram|duplicate|"
                    r"occurrence|counting)\b",
                    query
                )
            )
            return hash_map_usage or frequency_task

        return True

    def _is_document_relevant(self, doc, query, language):
        doc_id = doc.get("id", "")

        if doc_id.startswith("dsa_"):
            return self._has_dsa_pattern_signal(doc_id, query)

        if (
            doc_id == "lang_cpp_001"
            and language.lower() in {"cpp", "c++"}
        ):
            return self._has_cpp_vector_guideline_signal(query)

        return True

    def _get_lexical_score(self, query, query_words, doc):
        doc_text = self._get_doc_text(doc).lower()
        doc_words = self._tokenize(doc_text)

        score = 0.0

        common_words = query_words.intersection(doc_words)

        if query_words:
            score += len(common_words) / len(query_words)

        triggers = [
            trigger.lower()
            for trigger in doc.get("common_triggers", [])
        ]

        for trigger in triggers:
            if trigger in query:
                if trigger in {"vector", "vector<int>"}:
                    continue
                score += 2.0

        title_words = self._tokenize(doc.get("title", ""))

        if title_words:
            title_match = query_words.intersection(title_words)
            score += len(title_match) * 0.5

        return score

    def query_rag(self, query_code: str, language: str = "", top_k: int = 3):
        if not self.initialized:
            self.build_or_load_index()

        if not self.documents:
            return []

        clean_query = self._prepare_query(query_code)
        query_words = self._tokenize(clean_query)

        candidates = []

        for idx, doc in enumerate(self.documents):
            doc_language = doc.get("language", "").lower()

            if doc_language and language:
                if doc_language != language.lower():
                    continue

            if not self._is_document_relevant(
                doc,
                clean_query,
                language
            ):
                continue

            lexical_score = self._get_lexical_score(
                clean_query,
                query_words,
                doc
            )

            candidates.append((idx, lexical_score))

        if not candidates:
            return []

        semantic_scores = {}

        if self.client and self.vectors:
            try:
                response = self.client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=clean_query[:1000]
                )

                query_vector = np.array(
                    response.embeddings[0].values
                )

                for idx, _ in candidates:
                    document_vector = np.array(self.vectors[idx])

                    semantic_scores[idx] = max(
                        0.0,
                        cosine_similarity(query_vector, document_vector)
                    )

            except Exception as e:
                print("Vector query failed. Using lexical search:", e)

        ranked_results = []

        for idx, lexical_score in candidates:
            semantic_score = semantic_scores.get(idx, 0.0)
            normalized_lexical = min(lexical_score / 4.0, 1.0)

            if semantic_scores:
                final_score = (
                    0.65 * semantic_score
                    + 0.35 * normalized_lexical
                )

                if (
                    semantic_score >= 0.35
                    and normalized_lexical >= 0.10
                ) or normalized_lexical >= 0.50:
                    ranked_results.append((final_score, idx))

            else:
                final_score = lexical_score

                if lexical_score >= 1.0:
                    ranked_results.append((final_score, idx))

        ranked_results.sort(
            key=lambda item: item[0],
            reverse=True
        )

        results = []

        for score, idx in ranked_results[:top_k]:
            if semantic_scores and score < 0.30:
                continue

            if not semantic_scores and score < 0.5:
                continue

            doc_copy = dict(self.documents[idx])
            doc_copy["relevance_score"] = round(float(score), 3)
            results.append(doc_copy)

        return results


rag_engine = RAGEngine()
