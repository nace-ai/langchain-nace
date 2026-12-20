"""Rerank retrieved documents with Drex.

A keyword retriever returns every passage that shares a word with the question, in
corpus order. `NaceRerank` asks Drex, in one request, whether each passage helps answer
the question, sorts by that probability and drops passages below 0.5. Each passage
gets its own probability, so the 0.5 threshold can keep five passages, one, or none;
the other passages and their order can shift a score slightly, so choose a threshold
on representative queries and pin the model (for example `drex-max-v2`) if you rely on it.

    export NACE_API_KEY=nace_sk_...
    uv run python examples/rerank.py

The corpus is synthetic.
"""

from __future__ import annotations

import re
import warnings

from langchain_core._api import LangChainBetaWarning
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from langchain_nace import NaceRerank

warnings.filterwarnings("ignore", category=LangChainBetaWarning)

CORPUS = [
    "API keys are listed under Settings, then API keys, with the date each was created.",
    "To rotate an API key, open Settings, then API keys, and click Rotate next to the key.",
    "A rotated key keeps working for 24 hours, so deploy the new key before then.",
    "Invoices are emailed on the first day of each month.",
    "The office is closed on public holidays; the API keeps running.",
    "Usage per key is on the Usage page, grouped by day.",
]


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower())) - {"a", "an", "the", "i", "do", "how", "to"}


class KeywordRetriever(BaseRetriever):
    """Every document that shares a word with the query, in corpus order."""

    documents: list[Document]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return [d for d in self.documents if words(d.page_content) & words(query)]


def main() -> None:
    retriever = KeywordRetriever(documents=[Document(page_content=text) for text in CORPUS])
    rerank = NaceRerank(top_n=3, min_probability=0.5)
    query = "How do I rotate an API key without downtime?"
    candidates = retriever.invoke(query)
    print(f"{query}\n\nRetrieved {len(candidates)} passages; reranked by Drex:")
    ranked = rerank.compress_documents(candidates, query)
    for doc in ranked:
        print(f"  {doc.metadata['relevance_score']:.2f}  {doc.page_content}")
    assert ranked
    assert "Rotate" in ranked[0].page_content


if __name__ == "__main__":
    main()
