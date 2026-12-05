import json
import re
from pathlib import Path

import numpy as np

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CORPUS = (
    ROOT / "data" / "knowledge_base" / "evidence.json"
)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


class HybridRetriever:

    def __init__(
        self,
        corpus_path: str | Path = DEFAULT_CORPUS,
        *,
        excluded_topics: frozenset[str] = frozenset(),
    ):

        self.documents = json.loads(
            Path(corpus_path).read_text(
                encoding="utf-8"
            )
        )

        self.documents = [
            doc for doc in self.documents if doc["topic"] not in excluded_topics
        ]
        if not self.documents:
            raise ValueError("Knowledge base is empty")

        ids = [doc["id"] for doc in self.documents]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate evidence IDs")

        self.texts = [
            doc["text"] for doc in self.documents
        ]

        self.bm25 = BM25Okapi([
            tokenize(text) for text in self.texts
        ])

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
        )

        self.vectors = (
            self.vectorizer.fit_transform(self.texts)
        )

    def search(
        self,
        query: str,
        top_k: int = 3,
        method: str = "hybrid",
    ) -> list[dict]:

        if method not in {"bm25", "tfidf", "hybrid"}:
            raise ValueError("Unknown retrieval method")

        if not query.strip() or top_k <= 0:
            return []

        query_tokens = tokenize(query)

        bm25_scores = self.bm25.get_scores(
            query_tokens
        )

        query_vector = self.vectorizer.transform(
            [query]
        )

        vector_scores = cosine_similarity(
            query_vector,
            self.vectors,
        )[0]

        bm25_rank = [
            int(i)
            for i in np.argsort(-bm25_scores)
            if bm25_scores[i] > 0
        ]

        vector_rank = [
            int(i)
            for i in np.argsort(-vector_scores)
            if vector_scores[i] > 0
        ]

        scores = {}

        if method == "bm25":

            scores = {
                i: float(bm25_scores[i])
                for i in bm25_rank
            }

        elif method == "tfidf":

            scores = {
                i: float(vector_scores[i])
                for i in vector_rank
            }

        else:

            # Reciprocal Rank Fusion
            for ranking in [bm25_rank, vector_rank]:

                for rank, index in enumerate(
                    ranking, start=1
                ):

                    scores[index] = (
                        scores.get(index, 0.0)
                        + 1.0 / (60 + rank)
                    )

        ranked = sorted(
            scores,
            key=lambda i: (-scores[i], i),
        )[:top_k]

        return [
            {
                **self.documents[i],
                "retrieval_score": float(scores[i]),
                "retrieval_method": method,
            }
            for i in ranked
        ]
