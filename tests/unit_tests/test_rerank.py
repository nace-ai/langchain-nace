import asyncio
import re
import time
from typing import Any

import httpx
import pytest
from langchain_core.documents import Document
from langchain_core.tracers.context import collect_runs

import langchain_nace.rerank as rerank_module
from langchain_nace import (
    NaceAPIError,
    NaceAPIResponseValidationError,
    NaceClassifier,
    NaceRerank,
    Noul,
    __version__,
)
from langchain_nace.rerank import MAX_PASSAGE_BYTES_PER_REQUEST, _chunks
from tests.fakes import FakeDrex, Reply, error, ok_body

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
    # Requests run concurrently, so they can arrive in any order.
    assert sorted(len(b["questions"]) for b in drex.bodies) == [76, 512, 512]
    assert all(next(iter(b["questions"])) == "p0" for b in drex.bodies)
    assert len(ranked) == 1100
    assert ranked[0].metadata["relevance_score"] == 0.99
    assert ranked[0].metadata["i"] == 99  # the first 0.99, by input order


def test_chunks_split_by_count() -> None:
    assert _chunks([1] * 512) == [range(512)]
    assert _chunks([1] * 513) == [range(512), range(512, 513)]
    assert _chunks([]) == []


def test_chunks_split_by_bytes() -> None:
    sizes = [4_000] * 300
    chunks = _chunks(sizes)
    assert len(chunks) >= 2
    assert [i for chunk in chunks for i in chunk] == list(range(300))
    assert all(sum(sizes[i] for i in c) <= MAX_PASSAGE_BYTES_PER_REQUEST for c in chunks)


def test_oversize_passage_goes_alone() -> None:
    big = MAX_PASSAGE_BYTES_PER_REQUEST + 1
    assert _chunks([10, 10, big, 10]) == [range(2), range(2, 3), range(3, 4)]
    assert _chunks([big]) == [range(1)]


def test_passage_size_counts_utf8_bytes(make_rerank, drex: FakeDrex) -> None:
    prefix = len(b"Does this passage help answer the question?\n\nPassage:\n[0.5] ")
    # 3 bytes per character: two passages fit by characters but not by bytes.
    text = "\u20ac" * ((MAX_PASSAGE_BYTES_PER_REQUEST // 2 - prefix) // 3 + 1)
    documents = [Document(page_content=f"[0.5] {text}") for _ in range(2)]
    assert sum(len(d.page_content) for d in documents) < MAX_PASSAGE_BYTES_PER_REQUEST
    make_rerank().compress_documents(documents, "q")
    assert [len(b["questions"]) for b in drex.bodies] == [1, 1]


def test_uneven_chunks_map_back_to_their_documents(make_rerank, drex: FakeDrex) -> None:
    filler = "x" * 250_000
    # Sizes split into [0, 1], [2] (alone: over the budget), [3, 4].
    documents = [
        Document(page_content=f"[0.1] {filler}", metadata={"i": 0}),
        Document(page_content="[0.7] small", metadata={"i": 1}),
        Document(page_content=f"[0.3] {filler * 3}", metadata={"i": 2}),
        Document(page_content="[0.9] small", metadata={"i": 3}),
        Document(page_content="[0.5] small", metadata={"i": 4}),
    ]
    ranked = make_rerank().compress_documents(documents, "q")
    passages = sorted(
        [q["instructions"].split("Passage:\n")[1][:5] for q in b["questions"].values()]
        for b in drex.bodies
    )
    assert passages == [["[0.1]", "[0.7]"], ["[0.3]"], ["[0.9]", "[0.5]"]]
    assert [d.metadata["i"] for d in ranked] == [3, 1, 4, 2, 0]
    assert [d.metadata["relevance_score"] for d in ranked] == [0.9, 0.7, 0.5, 0.3, 0.1]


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


@pytest.fixture
def one_per_request(monkeypatch: pytest.MonkeyPatch, drex: FakeDrex) -> None:
    monkeypatch.setattr(rerank_module, "MAX_PASSAGES_PER_REQUEST", 1)
    drex.replies = [by_passage] * 20


def test_at_most_8_requests_in_flight(make_rerank, drex: FakeDrex, one_per_request) -> None:
    drex.delay = 0.02
    ranked = make_rerank().compress_documents(docs(*[0.5] * 19, 0.9), "q")
    assert len(drex.bodies) == 20
    assert drex.peak_in_flight == 8
    assert ranked[0].metadata["i"] == 19


async def test_at_most_8_requests_in_flight_async(
    make_rerank, drex: FakeDrex, one_per_request
) -> None:
    in_flight, peak = 0, 0

    async def slow(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return drex(request)

    rerank = make_rerank(http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(slow)))
    ranked = await rerank.acompress_documents(docs(*[0.5] * 19, 0.9), "q")
    assert len(drex.bodies) == 20
    assert peak == 8
    assert ranked[0].metadata["i"] == 19


def failing_first(body: dict[str, Any]) -> Reply:
    if "[0.0]" in body["questions"]["p0"]["instructions"]:
        return error(422, "Request too long")
    time.sleep(0.02)
    return by_passage(body)


def test_a_failure_stops_the_rest(make_rerank, drex: FakeDrex, one_per_request) -> None:
    drex.replies = [failing_first] * 20
    with pytest.raises(NaceAPIError, match="Request too long"):
        make_rerank(max_retries=0).compress_documents(docs(0.0, *[0.5] * 19), "q")
    assert len(drex.bodies) <= 8


async def test_a_failure_stops_the_rest_async(make_rerank, drex: FakeDrex, one_per_request) -> None:
    sent = 0

    async def transport(request: httpx.Request) -> httpx.Response:
        nonlocal sent
        sent += 1
        if b"[0.0]" not in request.content:
            await asyncio.sleep(0.02)
        return drex(request)

    drex.replies = [failing_first] * 20
    rerank = make_rerank(
        max_retries=0, http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(transport))
    )
    with pytest.raises(NaceAPIError, match="Request too long"):
        await rerank.acompress_documents(docs(0.0, *[0.5] * 19), "q")
    assert sent <= 8


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_each_request_is_one_nace_rerank_run(make_rerank, asynchronous: bool) -> None:
    rerank = make_rerank()
    with collect_runs() as cb:
        if asynchronous:
            await rerank.acompress_documents(docs(0.5), "q")
        else:
            rerank.compress_documents(docs(0.5), "q")
    assert [run.name for run in cb.traced_runs] == ["NaceRerank"]
    assert cb.traced_runs[0].child_runs == []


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


async def test_empty_documents_skip_the_query_check(make_rerank, drex: FakeDrex) -> None:
    assert make_rerank().compress_documents([], " ") == []
    assert await make_rerank().acompress_documents([], "") == []
    assert drex.requests == []


def test_repr_shows_the_model(make_rerank) -> None:
    assert "model='drex-max-v2'" in repr(make_rerank(model="drex-max-v2", top_n=3))


def test_rejects_an_empty_query(make_rerank, drex: FakeDrex) -> None:
    with pytest.raises(ValueError, match="query"):
        make_rerank().compress_documents(docs(0.1), " ")
    assert drex.requests == []
