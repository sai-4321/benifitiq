# Changelog

All notable changes to BenefitIQ. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.3.0] - 2026-12-10 - Sprint 6: Platform

### Added
- Five new typed, read-only MCP tools - nine in total: `get_accumulators`, `estimate_cost`,
  `find_network_providers`, `lookup_formulary`, `compare_plans`, on new synthetic tables (service costs, provider
  network, formulary, accumulators); keyword intent rules so the lookup agent calls them; citations validated;
  `care_agent` allow-list covers all eight plan tools (BIQ-24, #60)
- Kubernetes manifests (Kustomize base + kind and EKS overlays): API/UI Deployments with startup, liveness and
  readiness probes, CPU HorizontalPodAutoscaler (1-4 pods), PodDisruptionBudget, non-root locked-down
  containers, IRSA and internal ALB in the EKS example; `docs/KUBERNETES.md` (BIQ-25, #61)
- `GET /ready` readiness endpoint (503 until the member DB exists)
- CI job `k8s-kind`: deploys to a throwaway kind cluster and smoke-tests probes, Services, guardrails, the audit
  log and the HPA on every pull request (BIQ-25, #61)

### Changed
- Prompt version v1.3 (cost estimates, formulary, network and comparison rules)
- Docker image runs as numeric user 1000 so Kubernetes can enforce `runAsNonRoot`

### Fixed
- README Claude Desktop example now sets `BENEFITIQ_ALLOWED_TOOLS` (required since the default-deny change in
  #56) (#60)

## [1.2.0] - 2026-12-09 - Sprint 5: Production hardening

### Added
- Metadata filtering: booklet categories (general / preventive / drugs / DME) chosen from the question and the
  router's service, applied to BM25 and the Chroma query, with backfill; a test keeps every golden source in
  scope (BIQ-20, #53)
- Pluggable reranker `RERANKER=none|bedrock|llm`: Cohere Rerank 3.5 through the Bedrock Rerank API or Claude
  Haiku scoring, falling back to RRF order on errors (BIQ-20, #53)
- Multi-turn conversation memory: `session_id`, PII-masked turns with session-wide placeholders, token-budget
  trimming with key facts, and a `contextualize` node that rewrites follow-ups; `GET/DELETE /sessions/{id}`
  (BIQ-21, #54)
- Feedback loop: `response_id` on every answer, `POST /feedback` with masked comments, `GET /feedback/summary`,
  `scripts/export_feedback.py` to turn thumbs-down answers into eval candidates, UI thumbs (BIQ-22, #55)
- Role-based tool access (viewer, care_agent, care_manager, supervisor, auditor) enforced in the agent and in
  the MCP server (default deny); supervisor-only approval; hash-chained audit log with salted member refs and
  an auditor-only `GET /audit`; UI role picker (BIQ-23, #56)

### Changed
- Prompt version v1.2 (new contextualize prompt); retrieval settings are part of the cache key
- `/approve` and `/pending` now require the `supervisor` role (send `X-User-Role: supervisor`)

## [1.1.0] - 2026-11-24 - Sprint 4: Medicare claims

### Added
- CMS Blue Button 2.0 sandbox OAuth client (authorization code + PKCE, state checks, per-member token store,
  refresh) and `scripts/connect_bluebutton.py`; `docs/BLUE_BUTTON_SETUP.md` (BIQ-17, #45)
- FHIR ExplanationOfBenefit client and `get_claims_summary` MCP tool with minimum-necessary claim lines
  (BIQ-18, #46)
- Agents answer member claims-history questions ("Has M1001 had a mammogram in the last year?") from claims plus
  policy, with citations and human review (BIQ-19, #47)
- Python 3.12 dev container for GitHub Codespaces (#38); MIT license (#37)
- First live evaluation results on Bedrock recorded in the README (#40)

### Changed
- Summarizer prompt v1.1 (cache key bumped)

### Fixed
- Bedrock setup docs: long-term API key format and "not available for this account" troubleshooting (#36)
- Renamed Medicare.gov DME booklet URL (#39)
- Streamlit sidebar no longer dumps widget help text (#41)

## [1.0.0] - 2026-11-19 - Sprint 3: Ship it

### Added
- FastAPI service: `/health`, `/ask`, `/approve`, `/pending`, `/metrics`, generic 500 handler (BIQ-13, #31)
- Streamlit UI with citations, masked-prompt view, supervisor approval and live metrics (BIQ-14, #32)
- Evaluation harness: 44-question golden set; retrieval, answer, groundedness and system metrics (BIQ-15, #33)
- Docker image (non-root, healthcheck), docker-compose for API + UI, CI image build with smoke test,
  full README and AWS setup guide (BIQ-16, #34)

## [0.2.0] - 2026-11-19 - Sprint 2: Core AI

### Added
- Public Medicare.gov document downloader with atomic writes, PDF validation and SHA-256 manifest;
  `docs/DATA_SOURCES.md` (BIQ-6, #23)
- Synthetic member database (Faker + SQLite, fixed seed, every row flagged synthetic) (BIQ-7, #24)
- Page-level PDF loading and 800/120 page-bounded chunking with stable citation ids (BIQ-8, #25)
- Hybrid retrieval: ChromaDB + BM25 fused with Reciprocal Rank Fusion, keyword-only fallback, ingest script (BIQ-9, #26)
- Pydantic contracts, validate-and-retry JSON output, diskcache response cache, LangSmith tracing with redacted
  inputs and Bedrock cost estimates (BIQ-10, #27)
- MCP server with three typed, read-only member/plan tools and a stdio client (BIQ-11, #28)
- LangGraph multi-agent workflow with interrupt-based human review, citation validation, Claude injection
  classifier and the end-to-end request pipeline (BIQ-12, #29)

### Changed
- PII masking now runs before the prompt-injection guard, so no downstream component sees raw identifiers (#29)

### Fixed
- Raw member ID from tool results no longer reaches the LLM prompt (#29)

## [0.1.0] - 2026-11-19 - Sprint 1: Foundation

### Added
- Project skeleton, pinned tooling, pytest + ruff config and GitHub Actions CI (BIQ-1, #17)
- Typed settings from `.env` with validation and `SecretStr` keys; `.env.example` (BIQ-2, #18)
- Claude on Amazon Bedrock LLM layer: Sonnet 5 via Converse with Haiku 4.5 fallback, Titan Text Embeddings V2,
  offline hash embeddings, botocore timeouts and adaptive retries, `scripts/check_bedrock.py` (BIQ-3, #19)
- PII/PHI masking guardrail with reversible placeholders and member-ID extraction (BIQ-4, #20)
- Prompt-injection guardrail with seven named rules and a pluggable classifier hook (BIQ-5, #21)

### Fixed
- SQL injection rule no longer blocks plain English such as "select the best plan from the list" (#21)

[Unreleased]: https://github.com/sai-4321/benifitiq/compare/v1.3.0...HEAD
[1.3.0]: https://github.com/sai-4321/benifitiq/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/sai-4321/benifitiq/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/sai-4321/benifitiq/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/sai-4321/benifitiq/compare/v0.2.0...v1.0.0
[0.2.0]: https://github.com/sai-4321/benifitiq/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/sai-4321/benifitiq/releases/tag/v0.1.0
