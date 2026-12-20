"""`NaceRerank`: rerank retrieved documents by Drex's probability that each one helps."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, ClassVar

from langchain_core._api import beta
from langchain_core.callbacks import Callbacks
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.runnables import RunnableConfig
from pydantic import ConfigDict, Field, PrivateAttr, field_validator
from typing_extensions import override

from langchain_nace._version import __version__
from langchain_nace.classifier import NaceClassifier
from langchain_nace.types import ClassifierRequest, ClassifierResponse, Noul, Question

DEFAULT_INSTRUCTIONS = "Does this passage help answer the question?"
# Drex answers at most 512 questions per request; longer document lists are split.
MAX_PASSAGES_PER_REQUEST = 512
# Drex also caps a whole request at 262,144 tokens on drex-max-v2 (about 4 UTF-8 bytes per
# token) and 4 MiB; 600,000 bytes of questions stays well inside both, with room for the query.
MAX_PASSAGE_BYTES_PER_REQUEST = 600_000


class _RerankClassifier(NaceClassifier):
    """The classifier with the reranker's own client name, for traffic attribution."""

    _client_name: ClassVar[str] = f"langchain-nace-rerank/{__version__}"


@beta()
class NaceRerank(BaseDocumentCompressor):
    """Rerank documents with a Drex decision model instead of a cross-encoder or an LLM.

    Every document becomes one yes/no question about the query ("Does this passage help
    answer the question?"), asked together in one request. Documents come back by that
    probability, highest first, with it in `metadata["relevance_score"]`.

    Each passage gets its own probability of helping answer the query, so a threshold can
    keep five passages, one, or none. The other passages in the request and their order can
    shift a score slightly, so choose `min_probability` on representative queries and pin
    the model (for example `drex-max-v2`) if you rely on it.

    A request holds at most 512 passages and 600,000 bytes of questions; longer lists are
    split into several requests, at most 8 in flight, and the first failure stops the rest
    and is raised. A single passage over 600,000 bytes goes alone in its own request, and
    Drex answers or refuses it; nothing is truncated.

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
        """Return the documents by probability, highest first."""
        if not documents:
            return []
        _check_query(query)
        chunks, requests = self._requests(query, documents)
        responses = self._classifier.batch(requests, self._config(callbacks))
        return self._ranked(documents, chunks, responses)

    @override
    async def acompress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> Sequence[Document]:
        """Like `compress_documents`, asynchronously."""
        if not documents:
            return []
        _check_query(query)
        chunks, requests = self._requests(query, documents)
        responses = await self._classifier.abatch(requests, self._config(callbacks))
        return self._ranked(documents, chunks, responses)

    def __repr_args__(self) -> Iterator[tuple[str | None, Any]]:
        yield from super().__repr_args__()
        yield "model", self.model

    @staticmethod
    def _config(callbacks: Callbacks | None) -> RunnableConfig:
        # The classifier's batch runs at most 8 requests at once and stops sending after
        # the first failure, which it raises. Each request is one `NaceRerank` run.
        return {"callbacks": callbacks, "run_name": "NaceRerank"}

    def _requests(
        self, query: str, documents: Sequence[Document]
    ) -> tuple[list[range], list[ClassifierRequest]]:
        """One request per chunk: the query as state and a yes/no question per passage."""
        instructions = [f"{self.instructions}\n\nPassage:\n{doc.page_content}" for doc in documents]
        chunks = _chunks([len(text.encode()) for text in instructions])
        requests: list[ClassifierRequest] = []
        for chunk in chunks:
            # Named `p0`, `p1`, ... within each request.
            questions: dict[str, Question] = {
                f"p{i}": Noul(instructions=instructions[index]) for i, index in enumerate(chunk)
            }
            requests.append({"state": {"question": query}, "questions": questions})
        return chunks, requests

    def _ranked(
        self,
        documents: Sequence[Document],
        chunks: Sequence[range],
        responses: Sequence[ClassifierResponse],
    ) -> list[Document]:
        # The classifier has checked that every `pN` is a noul with a probability in [0, 1].
        probabilities = [
            response.nouls[f"p{i}"].noul
            for response, chunk in zip(responses, chunks, strict=True)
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


def _chunks(sizes: Sequence[int]) -> list[range]:
    """Split passages, given each one's question size in UTF-8 bytes, into requests.

    Greedy and in order: a request closes when the next passage would take it over
    `MAX_PASSAGES_PER_REQUEST` passages or `MAX_PASSAGE_BYTES_PER_REQUEST` bytes. A
    passage larger than the byte budget goes alone in its own request.
    """
    chunks: list[range] = []
    start, total = 0, 0
    for index, size in enumerate(sizes):
        if index > start and (
            index - start == MAX_PASSAGES_PER_REQUEST
            or total + size > MAX_PASSAGE_BYTES_PER_REQUEST
        ):
            chunks.append(range(start, index))
            start, total = index, 0
        total += size
    if sizes:
        chunks.append(range(start, len(sizes)))
    return chunks


__all__ = ["NaceRerank"]
