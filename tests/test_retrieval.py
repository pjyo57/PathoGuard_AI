import pytest

from src.rag.retriever import HybridRetriever


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever()


def test_corpus_loaded(retriever):
    assert len(retriever.documents) >= 8


def test_empty_query(retriever):
    assert retriever.search("") == []


def test_unknown_query(retriever):
    assert retriever.search("zzzxxyyqqq") == []


def test_top_k(retriever):
    results = retriever.search(
        "Gleason prostate glands",
        top_k=2,
    )

    assert 0 < len(results) <= 2


def test_valid_citations(retriever):
    results = retriever.search(
        "Gleason pattern 4"
    )

    known_ids = {
        doc["id"] for doc in retriever.documents
    }

    assert results

    for result in results:
        assert result["id"] in known_ids
        assert result["url"].startswith("https://")
        assert result["source_id"]


def test_pattern_four_retrieval(retriever):
    results = retriever.search(
        "cribriform fused glomeruloid glands"
    )

    ids = [result["id"] for result in results]

    assert "E002" in ids


def test_invalid_method(retriever):
    with pytest.raises(ValueError):
        retriever.search(
            "Gleason",
            method="invalid",
        )


def test_no_duplicate_results(retriever):
    results = retriever.search(
        "Gleason prostate carcinoma"
    )

    ids = [result["id"] for result in results]

    assert len(ids) == len(set(ids))
