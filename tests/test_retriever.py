"""Tests for the curated offline insurance FAQ retriever."""

from __future__ import annotations

import pytest

from src.retriever import INSURANCE_FAQS, InsuranceFAQRetriever


def test_curated_faq_corpus_size() -> None:
    assert len(INSURANCE_FAQS) >= 25
    ids = [item["id"] for item in INSURANCE_FAQS]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize(
    ("query", "expected_keyword"),
    [
        ("What is subrogation in auto claims?", "subrogation"),
        ("How does an insurance deductible work?", "deductible"),
        ("Explain comprehensive vs collision coverage", "comprehensive"),
        ("Compare term life and whole life insurance", "term life"),
        ("What happens during a billing grace period?", "grace period"),
        ("How do I appeal a denied claim?", "appeal"),
        ("What is insurance underwriting?", "underwriting"),
        ("What are life insurance riders?", "rider"),
    ],
)
def test_offline_tfidf_retriever_ranks_relevant_faq_first(
    query: str, expected_keyword: str
) -> None:
    retriever = InsuranceFAQRetriever(use_chromadb=False)
    results = retriever.retrieve(query, top_k=3)

    assert retriever.backend == "tfidf"
    assert len(results) == 3
    assert results[0]["score"] >= results[1]["score"] >= results[2]["score"]
    assert results[0]["score"] > 0.1
    top_text = f"{results[0]['question']} {results[0]['answer']}".lower()
    assert expected_keyword in top_text


def test_retriever_handles_empty_query() -> None:
    retriever = InsuranceFAQRetriever(use_chromadb=False)
    assert retriever.retrieve("   ", top_k=3) == []
