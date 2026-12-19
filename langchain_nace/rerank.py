"""`NaceRerank`: rerank retrieved documents by Drex's probability that each one helps."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any, ClassVar

from langchain_core._api import beta
from langchain_core.callbacks import Callbacks
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from pydantic import ConfigDict, Field, PrivateAttr, field_validator
from typing_extensions import override

from langchain_nace._version import __version__
from langchain_nace.classifier import NaceClassifier
from langchain_nace.types import ClassifierRequest, ClassifierResponse, Noul, Question

DEFAULT_INSTRUCTIONS = "Does this passage help answer the question?"
# Drex answers at most 512 questions per request; longer document lists are split.
MAX_PASSAGES_PER_REQUEST = 512


class _RerankClassifier(NaceClassifier):
    """The classifier with the reranker's own client name, for traffic attribution."""

    _client_name: ClassVar[str] = f"langchain-nace-rerank/{__version__}"


@beta()
class NaceRerank(BaseDocumentCompressor):
    """Rerank documents with a Drex decision model instead of a cross-encoder or an LLM.

    Every document becomes one yes/no question about the query ("Does this passage help
    answer the question?"), all asked in one request. Documents come back by that
    probability, highest first, with it in `metadata["relevance_score"]`. A passage's
    probability depends only on the query and that passage, not on the other candidates,
    so `min_probability` means the same on every query.

    Example:
        ```python
        from langchain_classic.retrievers import ContextualCompressionRetriever
        from langchain_nace import NaceRerank

        retriever = ContextualCompressionRetriever(
            base_compressor=NaceRerank(top_n=3, min_probability=0.5),
            base_retriever=vector_store.as_retriever(search_kwargs={"k": 20}),
        )
        retriever.invoke("How do I rotate an API key?")
        ```

    Args:
        top_n: Keep at most this many documents. `None` keeps every document that passes
            `min_probability`.
        min_probability: Drop documents whose probability is below this (0 to 1). `None`
            drops none.
        instructions: The yes/no question asked about each passage.
        **client_kwargs: Client configuration, as `NaceClassifier` takes it: `model`
            (default `drex-latest`), `api_key`, `base_url`, `timeout`, `max_retries`,
            `openrouter`, `model_kwargs`, `default_headers`, `http_client` and
            `http_async_client`.

    """

    top_n: int | None = Field(default=None, ge=1)
    min_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    instructions: str = DEFAULT_INSTRUCTIONS

    model_config = ConfigDict(extra="forbid")

    _classifier: NaceClassifier = PrivateAttr()

    def __init__(
        self,
        *,
        top_n: int | None = None,
        min_probability: float | None = None,
        instructions: str = DEFAULT_INSTRUCTIONS,
        **client_kwargs: Any,
    ) -> None:
        super().__init__(top_n=top_n, min_probability=min_probability, instructions=instructions)
        self._classifier = _RerankClassifier(**client_kwargs)

    @field_validator("instructions")
    @classmethod
    def _non_empty(cls, instructions: str) -> str:
        if not instructions.strip():
            message = "instructions must not be empty."
            raise ValueError(message)
        return instructions

    @property
    def model(self) -> str:
        """The Drex model that answers."""
        return self._classifier.model

    @override
    def compress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> Sequence[Document]:
        """Return the documents by probability, highest first; one request per 512."""
        _check_query(query)
        responses = [
            self._classifier.invoke(self._request(query, chunk), {"callbacks": callbacks})
            for chunk in _chunks(documents)
        ]
        return self._ranked(documents, responses)

    @override
    async def acompress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> Sequence[Document]:
        """Like `compress_documents`, sending the requests concurrently."""
        _check_query(query)
        responses = await asyncio.gather(
            *(
                self._classifier.ainvoke(self._request(query, chunk), {"callbacks": callbacks})
                for chunk in _chunks(documents)
            )
        )
        return self._ranked(documents, responses)

    def _request(self, query: str, documents: Sequence[Document]) -> ClassifierRequest:
        """The query as state and one yes/no question per passage, named `p0`, `p1`, ..."""
        questions: dict[str, Question] = {
            f"p{i}": Noul(instructions=f"{self.instructions}\n\nPassage:\n{doc.page_content}")
            for i, doc in enumerate(documents)
        }
        return {"state": {"question": query}, "questions": questions}

    def _ranked(
        self, documents: Sequence[Document], responses: Sequence[ClassifierResponse]
    ) -> list[Document]:
        # The classifier has checked that every `pN` is a noul with a probability in [0, 1].
        probabilities = [
            response.nouls[f"p{i}"].noul
            for response, chunk in zip(responses, _chunks(documents), strict=True)
            for i in range(len(chunk))
        ]
        # Stable sort: ties keep the retriever's order. Copies, so the caller's documents
        # keep their metadata.
        order = sorted(range(len(documents)), key=lambda i: -probabilities[i])
        return [
            documents[i].model_copy(
                update={"metadata": {**documents[i].metadata, "relevance_score": probabilities[i]}}
            )
            for i in order
            if self.min_probability is None or probabilities[i] >= self.min_probability
        ][: self.top_n]


def _check_query(query: str) -> None:
    if not query.strip():
        message = "NaceRerank needs a non-empty query."
        raise ValueError(message)


def _chunks(documents: Sequence[Document]) -> list[Sequence[Document]]:
    return [
        documents[start : start + MAX_PASSAGES_PER_REQUEST]
        for start in range(0, len(documents), MAX_PASSAGES_PER_REQUEST)
    ]


__all__ = ["NaceRerank"]
