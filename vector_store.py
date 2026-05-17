"""
retrieval.py — BM25 + TF-IDF search over SHL catalog. No model downloads needed.
"""

import json
import math
import re
from typing import Optional
from collections import Counter

TEST_TYPE_LABELS = {
    "A": "ability aptitude cognitive reasoning numerical verbal inductive deductive",
    "B": "biodata situational judgement judgment behavioral scenarios workplace",
    "C": "competencies",
    "D": "development 360 feedback multi-rater coaching",
    "E": "exercises assessment",
    "K": "knowledge skills technical programming coding software",
    "P": "personality behavior behaviour traits work style preferences",
    "S": "simulations practical hands-on interactive",
}

KEYWORD_BOOST = {
    "personality": ["P"],
    "behaviour": ["P"],
    "behavior": ["P"],
    "opq": ["P"],
    "papi": ["P"],
    "mq": ["P"],
    "motivation": ["P"],
    "leadership": ["P", "D", "C"],
    "management": ["P", "A", "C"],
    "cognitive": ["A"],
    "reasoning": ["A"],
    "numerical": ["A"],
    "verbal": ["A"],
    "inductive": ["A"],
    "deductive": ["A"],
    "abstract": ["A"],
    "aptitude": ["A"],
    "ability": ["A"],
    "java": ["K"],
    "python": ["K"],
    "javascript": ["K"],
    "js ": ["K"],
    "sql": ["K"],
    "react": ["K"],
    "angular": ["K"],
    "spring": ["K"],
    "node": ["K"],
    "aws": ["K"],
    "cloud": ["K"],
    "devops": ["K"],
    "c#": ["K"],
    "csharp": ["K"],
    "c++": ["K"],
    ".net": ["K"],
    "programming": ["K", "S"],
    "developer": ["K", "A"],
    "software": ["K", "A"],
    "coding": ["K", "S"],
    "debugging": ["S"],
    "technical": ["K", "A"],
    "machine learning": ["K"],
    "ml ": ["K"],
    "data science": ["K"],
    "testing": ["K"],
    "qa ": ["K"],
    "sales": ["P", "B"],
    "customer": ["B", "S"],
    "contact center": ["B", "S"],
    "call center": ["B", "S"],
    "simulation": ["S"],
    "situational": ["B"],
    "judgment": ["B"],
    "judgement": ["B"],
    "360": ["D"],
    "feedback": ["D"],
    "graduate": ["A", "B"],
    "entry level": ["A", "B"],
    "entry-level": ["A", "B"],
    "clerical": ["A"],
    "finance": ["A", "K"],
    "mechanical": ["A"],
    "retail": ["B", "P"],
    "healthcare": ["B", "P"],
}


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer, lowercase."""
    text = text.lower()
    tokens = re.findall(r"[a-z0-9#\+\.]+", text)
    return [t for t in tokens if len(t) >= 2]


def _doc_text(a: dict) -> str:
    type_text = " ".join(TEST_TYPE_LABELS.get(t, t) for t in a.get("test_types", []))
    return " ".join(filter(None, [
        a.get("name", ""),
        a.get("description", ""),
        type_text,
        " ".join(a.get("job_levels", [])),
        " ".join(a.get("job_families", [])),
        " ".join(a.get("keywords", [])),
    ]))


class BM25:
    """Minimal BM25 implementation — no external deps."""
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: list[list[str]] = []
        self.df: Counter = Counter()
        self.idf: dict[str, float] = {}
        self.avgdl: float = 0.0
        self.N: int = 0

    def fit(self, docs: list[str]) -> None:
        self.corpus = [_tokenize(d) for d in docs]
        self.N = len(self.corpus)
        self.avgdl = sum(len(d) for d in self.corpus) / max(self.N, 1)
        self.df = Counter()
        for doc in self.corpus:
            for term in set(doc):
                self.df[term] += 1
        self.idf = {}
        for term, freq in self.df.items():
            self.idf[term] = math.log((self.N - freq + 0.5) / (freq + 0.5) + 1)

    def score(self, query_tokens: list[str], doc_idx: int) -> float:
        doc = self.corpus[doc_idx]
        doc_len = len(doc)
        tf_map = Counter(doc)
        score = 0.0
        for term in query_tokens:
            if term not in tf_map:
                continue
            idf = self.idf.get(term, 0.0)
            tf = tf_map[term]
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
            score += idf * (numerator / denominator)
        return score

    def get_scores(self, query: str) -> list[float]:
        q_tokens = _tokenize(query)
        return [self.score(q_tokens, i) for i in range(self.N)]


class CatalogVectorStore:
    """BM25-based retrieval with keyword boosting. Drop-in replacement."""

    def __init__(self, catalog_path: str = "catalog.json"):
        self.assessments: list[dict] = []
        self._bm25: Optional[BM25] = None
        self._catalog_path = catalog_path

    def build(self) -> None:
        with open(self._catalog_path) as f:
            self.assessments = json.load(f)
        print(f"[Retrieval] Loaded {len(self.assessments)} assessments")
        docs = [_doc_text(a) for a in self.assessments]
        self._bm25 = BM25()
        self._bm25.fit(docs)
        print(f"[Retrieval] BM25 index built over {len(docs)} documents")

    def search(
        self,
        query: str,
        top_k: int = 10,
        filter_types: Optional[list[str]] = None,
    ) -> list[dict]:
        if not self._bm25:
            raise RuntimeError("Call build() first")

        scores = self._bm25.get_scores(query)
        ql = query.lower()

        # Apply keyword boosts directly to scores
        for i, a in enumerate(self.assessments):
            boost = 0.0
            name_lower = a["name"].lower()
            desc_lower = a.get("description", "").lower()

            # Name token overlap
            for word in _tokenize(query):
                if word in name_lower:
                    boost += 3.0

            # Domain keyword → type boost
            for kw, types in KEYWORD_BOOST.items():
                if kw in ql:
                    if any(t in a.get("test_types", []) for t in types):
                        boost += 1.5

            # Description token match
            for word in _tokenize(query):
                if len(word) > 3 and word in desc_lower:
                    boost += 0.5

            scores[i] += boost

        # Sort by score
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

        seen_urls, final = set(), []
        for idx, score in ranked:
            a = self.assessments[idx]

            # Type filter
            if filter_types:
                allowed = [t.upper() for t in filter_types]
                if not any(t in a.get("test_types", []) for t in allowed):
                    continue

            if a["url"] not in seen_urls:
                seen_urls.add(a["url"])
                final.append(a)
            if len(final) >= top_k:
                break

        # If filter returned nothing, re-run without filter
        if not final and filter_types:
            return self.search(query, top_k=top_k, filter_types=None)

        return final

    def get_by_name(self, name: str) -> Optional[dict]:
        nl = name.lower().strip()
        for a in self.assessments:
            if a["name"].lower() == nl:
                return a
        for a in self.assessments:
            if nl in a["name"].lower() or a["name"].lower() in nl:
                return a
        tokens = set(_tokenize(nl))
        best, best_score = None, 0
        for a in self.assessments:
            overlap = len(tokens & set(_tokenize(a["name"])))
            if overlap > best_score:
                best, best_score = a, overlap
        return best if best_score >= 1 else None

    def get_all_names(self) -> list[str]:
        return [a["name"] for a in self.assessments]
