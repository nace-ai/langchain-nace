"""Live contract test for `NaceRerank` against Drex (prod by default). Synthetic data only."""

from __future__ import annotations

from langchain_core.documents import Document

from langchain_nace import NaceRerank
from tests.integration_tests.conftest import BASE_URL, KEY

PASSAGES = [
    "Our office is closed on public holidays.",
    "To rotate an API key, open Settings, then API keys, and click Rotate next to the key.",
    "The cafeteria serves lunch from noon to 2 pm.",
]


async def test_rerank_puts_the_answer_first() -> None:
    rerank = NaceRerank(api_key=KEY, base_url=BASE_URL, min_probability=0.5)
    documents = [Document(page_content=text) for text in PASSAGES]
    query = "How do I rotate an API key?"
    ranked = rerank.compress_documents(documents, query)
    assert [d.page_content for d in ranked] == [PASSAGES[1]]
    assert ranked[0].metadata["relevance_score"] > 0.5
    unfiltered = await NaceRerank(api_key=KEY, base_url=BASE_URL).acompress_documents(
        documents, query
    )
    assert unfiltered[0].page_content == PASSAGES[1]
    assert len(unfiltered) == 3
