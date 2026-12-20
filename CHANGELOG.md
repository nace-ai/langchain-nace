# Changelog

Notable changes per release. Versions before 0.2.0 have no changelog entry; the
[commit history](https://github.com/nace-ai/langchain-nace/commits/main) covers them.

## 0.5.0 - 2026-12-19

### Added

- `NaceRerank`, a document compressor for RAG that reranks retrieved documents by Drex's probability
  that each passage helps answer the query. One `noul` question per document, asked together in one
  request; documents come back highest first, as new objects with the probability in
  `metadata["relevance_score"]`. `top_n` and `min_probability` choose what to keep, and it takes
  `NaceClassifier`'s client configuration. Works with `ContextualCompressionRetriever`; see
  `examples/rerank.py`. Each passage gets its own probability of helping answer the query, so a
  threshold can keep five passages, one, or none. The other passages in the request and their order
  can shift a score slightly, so choose `min_probability` on representative queries and pin the model
  (for example `drex-max-v2`) if you rely on it.
- A request holds at most 512 passages and 600,000 bytes of questions; longer lists are split into
  several requests, at most 8 in flight, and the first failure stops the rest and is raised. A single
  passage over 600,000 bytes goes alone in its own request. Each request is one `NaceRerank` run in
  traces. An empty document list returns `[]` without checking the query.
- `NaceRerank` identifies itself to Drex as `langchain-nace-rerank/<version>` (`X-Nace-Client` and
  `User-Agent`). The User-Agent now follows each request's `X-Nace-Client`, so a shared `http_client`
  names each component correctly.

## 0.4.0 - 2026-12-19

### Changed

- The default model is `drex-latest`, Drex's alias for its newest model (`drex-max-v2` today). It was
  `drex-max`, an id Drex retired. Drex answered it with its replacement, so results don't change, but
  OpenRouter stopped serving `nace-ai/drex-max` on 2026-12-19. Pin `drex-max-v2` if you need results
  that never change.
- Images are no longer refused for `drex-v2.0` and `drex-v1.5`. Both ids are retired, and Drex answers
  them with `drex-max-v2`, which reads images. `is_text_only()` and `NaceImageModelError` stay for
  any text-only model Drex ships later.
- The README's OpenRouter example uses `nace-ai/drex-max-v2`, and error messages suggest
  `model='drex-latest'`.
- The live tests use `drex-latest` and `drex-max-v2`, and OpenRouter's `nace-ai/drex-max-v2`.

## 0.3.2 - 2026-12-19

No change to the package's code; the version moves so PyPI shows the new description and keywords.

### Changed

- The PyPI description leads with the task: a LangChain document loader that turns scanned PDFs into
  Markdown with OCR and tables, plus text classification with calibrated probabilities.
- PyPI keywords add `langchain-document-loader`, `pdf-to-markdown`, `table-extraction`,
  `document-parsing`, `rag`, `text-classification` and `model-routing`.

## 0.3.1 - 2026-12-18

No change to the package's code; the version moves so PyPI shows the current README.

### Changed

- The README has a "Use it for" section that links the task guides: classifying text with
  probabilities, LLM-as-a-judge, checking an agent's tool calls, and scanned PDFs to Markdown.
- The README says `drex-latest` is `drex-max-v2` today; it said `drex-max-v1.2`.
- PyPI keywords add `pdf`, `ocr` and `llm-as-a-judge`.
- The live tests run their agent LLMs on OpenRouter and send Drex calls to `drex-latest`.

## 0.3.0 - 2026-12-09

### Changed

- `NaceDocumentLoader` asks NDI for Markdown tables (`output.table_format: "markdown"`),
  so a table in the Markdown is a pipe table instead of an HTML `<table>` (NDI's own
  default). The new `table_format` argument (`"markdown"` or `"html"`) chooses; it is
  added to an `output` given in `parse_kwargs`, and setting `output.table_format` there
  is refused. These are the settings the Open WebUI adapter uses; the README example
  chunks by page (`chunking="page"`).

## 0.2.1 - 2026-12-09

### Fixed

- A local file uploaded with `workspace_id` (`NaceDocumentLoader`, `NaceExtractTool`)
  is now deleted after the read. The clean-up called
  `DELETE /v1/documents/workspaces/{ws}/files/{id}`, which serves only the account's
  own upload workspace and answers 404 for a named one, so the file stayed in the
  workspace and counted against its storage (the failure was only logged). A file in
  a named workspace is now deleted with `client.workspaces.files.delete(...)`, which
  waits for the `file_delete` job; a job that has not succeeded is logged as a failed
  clean-up. Uploads without `workspace_id` are deleted as before. After a
  `503 job_pending` the error message names the matching delete call.

## 0.2.0 - 2026-11-20

### Added — Nace Document Intelligence (NDI)

- `NaceDocumentLoader`: parse one local file (uploaded, then deleted) or public
  `https://` URL to Markdown, whole or chunked by page or section.
- `NaceExtractTool`: extract structured fields (a JSON Schema subset) from one
  document, with per-field status, confidence and quoted source text.
- `NaceSearchTool`: answer a question from an ingested workspace, with confidence
  and the evidence it cites (file, page, quote).
- Each component deletes the job it created — and the file it uploaded — after the
  read, also on failure; a failed clean-up is logged, not raised. The one exception
  is a `503 job_pending` on a local source: the uploaded file is kept, because the
  pending job and its replay need it, and the error message names the workspace and
  file and shows the `client.documents.delete_file(...)` call that deletes it.
- `timeout` (300 s by default) bounds the job (it starts after any local-file upload): the job's create request, its
  wait and a truncated-content download. The create's hold, every poll's HTTP timeout
  and the SDK retries all stop at the budget, and no poll is sent after it; past it
  the job is cancelled and `NaceAPITimeoutError` is raised. The bound is
  best-effort: a request already in flight, an SDK retry or the clean-up can run
  slightly past the deadline.
- After a `503` with code `job_pending` the raised error keeps the request's
  `idempotency_key` (`NaceAPIError.idempotency_key`): the job may still run, and
  resending the same body with that key resumes it instead of starting another.
- A succeeded job whose result is missing or empty raises
  `NaceAPIResponseValidationError` instead of returning empty output (no chunks,
  null extract data, an empty or missing answer).
- Error redaction covers the message, the upstream body kept on `.body`, the
  exception chain and the SDK's DEBUG wire log, so an echoed API key survives
  nowhere; the tools' pydantic validation errors do not echo the api key either.
- With `response_format="content"` both tools return the JSON answer only; the raw
  job result stays out of the model-facing content.

### Changed

- Requires `nace-sdk>=0.9.0` (from 0.3.0; the last release without this requirement
  is 0.1.5). On nace-sdk 0.9.0 an API redirect to a different scheme, host or port
  is refused — the call raises `NaceError` and nothing is sent to the redirect
  target — where earlier SDKs followed it with credentials, cookies and internal
  deployment headers stripped. Same-origin redirects still retain credentials.
  Point `NACE_BASE_URL` at the final origin, keep redirects same-origin, or pin
  `langchain-nace==0.1.5` together with an older `nace-sdk` (`nace-sdk==0.3.0` is known to follow these redirects) while you migrate.
