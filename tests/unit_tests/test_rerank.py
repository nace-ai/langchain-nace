import asyncio
import re
from typing import Any

import httpx
import pytest
from langchain_core.documents import Document

from langchain_nace import (
    NaceAPIResponseValidationError,
    NaceClassifier,
    NaceRerank,
    Noul,
    __version__,
)
from tests.fakes import FakeDrex, Reply, ok_body

# Each test passage carries the probability the fake Drex gives it, e.g. "[0.7] text".
SCORE = re.compile(r"Passage:\n\[([0-9.]+)\]")


def by_passage(body: dict[str, Any]) -> Reply:
    overrides = {
        name: {"type": "noul", "noul": float(SCORE.search(q["instructions"])[1])}
        for name, q in body["questions"].items()
    }
    return 200, {}, ok_body(body, overrides)


def docs(*probabilities: float) -> list[Document]:
    return [
        Document(page_content=f"[{p}] passage {i}", metadata={"i": i})
        for i, p in enumerate(probabilities)
    ]


@pytest.fixture
def make_rerank(drex: FakeDrex, sleeps: list[float]):
    drex.replies = [by_passage] * 10

    def make(**kwargs: Any) -> NaceRerank:
        options: dict[str, Any] = {
            "api_key": "nace_sk_test",
            "base_url": "https://drex.test",
            "http_client": httpx.Client(transport=drex.transport()),
            "http_async_client": httpx.AsyncClient(transport=drex.async_transport()),
        }
        return NaceRerank(**{**options, **kwargs})

    return make


def test_one_request_with_a_noul_per_document(make_rerank, drex: FakeDrex) -> None:
    make_rerank().compress_documents(docs(0.1, 0.2, 0.3), "How do refunds work?")
    assert len(drex.bodies) == 1
    body = drex.bodies[0]
    assert body["state"] == {"question": "How do refunds work?"}
    assert body["model"] == "drex-latest"
    assert list(body["questions"]) == ["p0", "p1", "p2"]
    assert body["questions"]["p1"] == {
        "type": "noul",
        "instructions": "Does this passage help answer the question?\n\nPassage:\n[0.2] passage 1",
    }


def test_custom_instructions(make_rerank, drex: FakeDrex) -> None:
    make_rerank(instructions="Is this about billing?").compress_documents(docs(0.5), "q")
    instructions = drex.bodies[0]["questions"]["p0"]["instructions"]
    assert instructions.startswith("Is this about billing?\n\nPassage:\n")


def test_ranks_by_probability_and_keeps_ties_in_order(make_rerank) -> None:
    ranked = make_rerank().compress_documents(docs(0.2, 0.9, 0.5, 0.9), "q")
    assert [d.metadata["i"] for d in ranked] == [1, 3, 2, 0]
    assert [d.metadata["relevance_score"] for d in ranked] == [0.9, 0.9, 0.5, 0.2]


def test_top_n_and_min_probability(make_rerank) -> None:
    documents = docs(0.2, 0.9, 0.5, 0.7)
    assert [d.metadata["i"] for d in make_rerank(top_n=2).compress_documents(documents, "q")] == [
        1,
        3,
    ]
    kept = make_rerank(min_probability=0.5).compress_documents(documents, "q")
    assert [d.metadata["i"] for d in kept] == [1, 3, 2]
    both = make_rerank(top_n=1, min_probability=0.95).compress_documents(documents, "q")
    assert both == []


def test_inputs_are_not_mutated(make_rerank) -> None:
    documents = docs(0.2, 0.9)
    ranked = make_rerank().compress_documents(documents, "q")
    assert documents[0].metadata == {"i": 0}
    assert documents[1].metadata == {"i": 1}
    assert ranked[0] is not documents[1]
    assert ranked[0].page_content == documents[1].page_content


def test_empty_input_sends_nothing(make_rerank, drex: FakeDrex) -> None:
    assert make_rerank().compress_documents([], "q") == []
    assert drex.requests == []


async def test_empty_input_sends_nothing_async(make_rerank, drex: FakeDrex) -> None:
    assert await make_rerank().acompress_documents([], "q") == []
    assert drex.requests == []


def test_splits_into_requests_of_512(make_rerank, drex: FakeDrex) -> None:
    probabilities = [round((i % 100) / 100, 2) for i in range(1100)]
    ranked = make_rerank().compress_documents(docs(*probabilities), "q")
    assert [len(b["questions"]) for b in drex.bodies] == [512, 512, 76]
    assert next(iter(drex.bodies[1]["questions"])) == "p0"
    assert len(ranked) == 1100
    assert ranked[0].metadata["relevance_score"] == 0.99
    assert ranked[0].metadata["i"] == 99  # the first 0.99, by input order


async def test_splits_into_concurrent_requests_async(make_rerank, drex: FakeDrex) -> None:
    in_flight, peak = 0, 0

    async def slow(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return drex(request)

    rerank = make_rerank(http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(slow)))
    ranked = await rerank.acompress_documents(docs(*[0.5] * 1024, 0.9), "q")
    assert sorted(len(b["questions"]) for b in drex.bodies) == [1, 512, 512]
    assert peak == 3
    assert ranked[0].metadata["i"] == 1024
    assert [d.metadata["i"] for d in ranked[1:4]] == [0, 1, 2]


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {"type": "choice", "choice": "a", "confidence": 1.0, "probabilities": {"a": 1.0}},
        {"type": "noul", "noul": 1.5},
    ],
)
def test_missing_or_invalid_answer_raises(make_rerank, drex: FakeDrex, answer) -> None:
    def reply(body: dict[str, Any]) -> Reply:
        payload = ok_body(body)
        if answer is None:
            del payload["answers"]["p1"]
        else:
            payload["answers"]["p1"] = answer
        return 200, {}, payload

    drex.replies = [reply]
    with pytest.raises(NaceAPIResponseValidationError):
        make_rerank().compress_documents(docs(0.1, 0.2), "q")


async def test_invalid_answer_raises_async(make_rerank, drex: FakeDrex) -> None:
    drex.replies = [lambda body: (200, {}, {**ok_body(body), "answers": {}})]
    with pytest.raises(NaceAPIResponseValidationError):
        await make_rerank().acompress_documents(docs(0.1), "q")


def test_client_name_is_the_reranker_s(make_rerank, drex: FakeDrex) -> None:
    make_rerank().compress_documents(docs(0.1), "q")
    headers = drex.requests[0].headers
    assert headers["x-nace-client"] == f"langchain-nace-rerank/{__version__}"
    assert headers["user-agent"] == f"langchain-nace-rerank/{__version__}"
    assert headers["authorization"] == "Bearer nace_sk_test"


async def test_shared_client_names_each_component(drex: FakeDrex, sleeps: list[float]) -> None:
    http = httpx.AsyncClient(transport=drex.async_transport())
    common: dict[str, Any] = {"api_key": "k", "base_url": "https://drex.test"}
    rerank = NaceRerank(http_async_client=http, **common)
    classifier = NaceClassifier(http_async_client=http, **common)
    await rerank.acompress_documents([Document(page_content="x")], "q")
    await classifier.ainvoke({"state": "x", "questions": {"q": Noul(instructions="?")}})
    agents = [r.headers["user-agent"] for r in drex.requests]
    assert agents == [f"langchain-nace-rerank/{__version__}", f"langchain-nace/{__version__}"]


def test_model_comes_from_the_client_configuration(make_rerank, drex: FakeDrex) -> None:
    rerank = make_rerank(model="drex-max-v2")
    assert rerank.model == "drex-max-v2"
    rerank.compress_documents(docs(0.1), "q")
    assert drex.bodies[0]["model"] == "drex-max-v2"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"top_n": 0},
        {"min_probability": -0.1},
        {"min_probability": 1.1},
        {"instructions": "  "},
        {"timeout": 1},  # validated by the classifier configuration
        {"modle": "typo"},
    ],
)
def test_rejects_invalid_configuration(make_rerank, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        make_rerank(**kwargs)


def test_rejects_an_empty_query(make_rerank, drex: FakeDrex) -> None:
    with pytest.raises(ValueError, match="query"):
        make_rerank().compress_documents(docs(0.1), " ")
    assert drex.requests == []
