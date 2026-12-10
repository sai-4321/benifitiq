# BenefitIQ - Health Plan Benefits & Policy Assistant

[![CI](https://github.com/sai-4321/benifitiq/actions/workflows/ci.yml/badge.svg)](https://github.com/sai-4321/benifitiq/actions/workflows/ci.yml)

An AI assistant for care teams that answers **Medicare coverage** and **member plan** questions with citations,
built on **Claude via Amazon Bedrock**: hybrid RAG over public Medicare.gov booklets, a **LangGraph** multi-agent
workflow, **MCP** tools for member data, PHI masking, prompt-injection guards and **human-in-the-loop** review.

> **Data policy:** public Medicare.gov publications (public domain) and **synthetic** members only - no real
> patient data, ever. See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

## Architecture

```mermaid
flowchart LR
    U[Care team / Streamlit UI] -->|HTTP| API[FastAPI]
    API --> P[Pipeline]
    P --> M[PII/PHI masking]
    M --> G[Injection guard<br/>rules + optional Claude]
    G --> C{Cache hit?}
    C -->|yes| API
    C -->|no| R[Router agent]
    R -->|policy| RET[Retriever<br/>Chroma + BM25 + RRF]
    R -->|member| L[Lookup agent<br/>MCP tools]
    R -->|both| RET --> L
    R -->|out of scope| X[Refuse]
    RET --> S[Summarizer<br/>JSON + citations]
    L --> S
    S --> H{Human review<br/>needed?}
    H -->|yes| HR[interrupt -> supervisor approves/rejects]
    H -->|no| OUT[Answer, un-masked for the user]
    HR --> OUT
    subgraph Bedrock[Amazon Bedrock]
      SON[Claude Sonnet 5] -.fallback.-> HAI[Claude Haiku 4.5]
      TIT[Titan Text Embeddings V2]
    end
    R & S -.-> SON
    RET -.-> TIT
    L --> DB[(Synthetic SQLite<br/>read-only)]
```

## Tech stack

| Area | Tools |
|---|---|
| LLM + embeddings | Claude Sonnet 5 / Haiku 4.5 and Titan Text Embeddings V2 on Amazon Bedrock (boto3, langchain-aws) |
| Agents | LangGraph (state machine, conditional routing, `interrupt()` human review, checkpointer) |
| Retrieval | pypdf, LangChain text splitters, ChromaDB, rank-bm25, Reciprocal Rank Fusion |
| Tools | Model Context Protocol (official Python SDK, FastMCP, stdio) |
| Reliability | Pydantic v2 contracts, validate-and-retry JSON, tenacity, botocore adaptive retries, model fallback, diskcache |
| Safety | PII/PHI masking, prompt-injection rules + Claude classifier, minimum-necessary tool data |
| Observability | LangSmith tracing (redacted inputs), token + cost accounting, `/metrics` |
| Serving | FastAPI, Streamlit, Docker, docker-compose, Kubernetes (Kustomize, HPA, probes; tested on kind in CI) |
| Quality | pytest (offline: Bedrock stubbed, fake LLM), ruff, GitHub Actions CI, 44-question eval harness |

## Quick start (Windows PowerShell)

Prerequisites: Python 3.12, Git, and an AWS account with Claude enabled on Bedrock - see
**[docs/AWS_SETUP.md](docs/AWS_SETUP.md)** (about 20 minutes, once).

```powershell
git clone https://github.com/sai-4321/benifitiq.git
cd benifitiq
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env              # then paste your Bedrock API key (or use "aws configure")

python scripts/check_bedrock.py          # 3 x OK = Claude + Titan reachable
python scripts/download_docs.py          # 4 public Medicare.gov PDFs
python scripts/generate_synthetic_data.py
python scripts/ingest.py                 # chunks + Titan embeddings -> ChromaDB

uvicorn app.api.main:app --port 8000     # terminal 1  (docs: http://localhost:8000/docs)
streamlit run ui/streamlit_app.py        # terminal 2  (http://localhost:8501)
```

Or with Docker: `docker compose up --build` (after the download / generate / ingest steps, which fill `./data`).

Or on Kubernetes: `kubectl apply -k deploy/k8s/overlays/kind` - API and UI Deployments with startup /
liveness / readiness probes, a CPU HorizontalPodAutoscaler (1-4 pods) and a PodDisruptionBudget. CI deploys it to
a throwaway kind cluster on every PR; see [docs/KUBERNETES.md](docs/KUBERNETES.md) (EKS mapping included, no paid
resources created).

Run the tests (no AWS needed): `pytest` - and the evaluation: `python evals/run_eval.py`.

## Configuration

All settings live in one typed class, `app/config.py`, loaded from `.env` (documented in `.env.example`).
Real environment variables override `.env`, which overrides the defaults in code. Keys are `SecretStr` and never
appear in logs. `.env` is git-ignored - never commit it.

## AI models (all on Amazon Bedrock)

| Role | Model | Setting |
|---|---|---|
| Main LLM | Claude Sonnet 5 | `BEDROCK_CHAT_MODEL_ID=us.anthropic.claude-sonnet-5` |
| Automatic fallback | Claude Haiku 4.5 | `BEDROCK_FALLBACK_MODEL_ID` (`none` = off) |
| Embeddings | Amazon Titan Text Embeddings V2 (1024-d) | `BEDROCK_EMBED_MODEL_ID` |

If Sonnet fails (throttling, timeout, outage), botocore retries with back-off and LangChain re-sends the
same request to Haiku. Check your AWS setup once with:

```powershell
python scripts/check_bedrock.py
```

Tests never call AWS: they stub Bedrock with botocore's `Stubber`.

## Guardrails: PII/PHI masking

Before any text reaches Claude, logs or the cache, `app/guardrails/pii.py` swaps identifiers for placeholders:

```
Patient John Smith (M1003), SSN 123-45-6789, call 469-555-0134
-> Patient [NAME_1] ([MEMBER_ID_1]), SSN [SSN_1], call [PHONE_1]
```

Detected: SSN, Medicare Beneficiary Identifier (MBI), email, phone, date of birth, member ID, and names after
cue words (patient, member, named, Dr., Mr./Mrs./Ms.). The placeholder map never leaves the API process, so the
answer can be un-masked only for the authorized user. Production upgrade: Amazon Comprehend Medical `DetectPHI`
or Amazon Bedrock Guardrails sensitive-information filters.

## Guardrails: prompt injection

`app/guardrails/injection.py` checks every (masked) question before any LLM call:

1. **Rules** (always on, ~0 ms): named regex rules for instruction override, system-prompt leaks, role hijack,
   jailbreak keywords, bulk data exfiltration ("list all members' SSNs"), SQL/code and fake system tags.
2. **Classifier** (optional): a pluggable `(text) -> (is_injection, reason)` hook for attacks the rules miss.
   If it errors, the rules-only result stands - the guard never crashes a request.

Blocks are explainable (rule names are returned and logged; the attack text never is). The test suite checks
both directions: every attack is blocked, and look-alike normal questions ("Can a plan ignore a prior
authorization request?") are not.

## Guardrails: role-based access and audit log

Each request carries a role (`X-User-Role`, default `DEFAULT_ROLE`) and a user (`X-User-Id`):

| Role | Member plan tools | Claims history | Approve answers | Read audit log |
|---|---|---|---|---|
| viewer | - | - | - | - |
| care_agent | yes (8 plan tools) | - | - | - |
| care_manager | yes | yes | - | - |
| supervisor | yes | yes | yes | - |
| auditor | - | - | - | yes |

Policy questions are open to everyone. Tool access is enforced **twice**: the lookup agent only calls tools the
role allows, and the MCP server process for that request is started with `BENEFITIQ_ALLOWED_TOOLS` and refuses
anything else (unset = no tools, default deny). `/approve` and `/pending` need `supervisor`; `/audit` needs
`auditor`. Denials return 403 and are audited.

The **audit log** (`data/audit/audit.jsonl`) records who asked, which member (as a salted hash, never the raw ID),
which tools ran, what was denied, approvals and feedback - no question text. Each entry stores the previous
entry's hash, so editing or deleting a line breaks the chain; `GET /audit` reports `integrity.ok` and the first
broken entry. The headers are a demo stand-in: production reads the role from verified SSO / Cognito claims.

## Retrieval (hybrid RAG)

```powershell
python scripts/download_docs.py   # 4 public Medicare.gov PDFs -> data/raw/
python scripts/ingest.py          # pages -> 800/120 chunks -> Titan embeddings -> ChromaDB + chunks.jsonl
```

Each question runs two searches and fuses them with Reciprocal Rank Fusion (`score = sum 1/(60 + rank)`):
vector search (Titan embeddings in ChromaDB) finds meaning ("mobility aid" -> walkers), BM25 finds exact terms
("Part B", "63 days"). If the embedding call fails, keyword results still come back.
Production mapping: Amazon OpenSearch Serverless hybrid query, or Bedrock Knowledge Bases.

**Metadata filtering** (`METADATA_FILTERING=true`): each booklet has a category (general handbook, preventive,
drugs, DME). Keyword rules on the question (plus the router's service) pick the categories to search, and both
BM25 and the Chroma query (`where={"source": {"$in": [...]}}`) are restricted to them. The handbook is always
included, and if the filter leaves fewer than `top_k` hits, unfiltered hits are backfilled. A test checks that the
filter never drops a document the golden set expects.

**Reranking** (`RERANKER=none|bedrock|llm`): the top `RERANK_CANDIDATES` fused chunks are re-scored by a model
that reads the question and passage together - Cohere Rerank 3.5 through the Bedrock Rerank API, or Claude Haiku
scoring each passage 0-3. Any reranker error falls back to the RRF order. Compare settings with the eval:
`RERANKER=none python evals/run_eval.py --no-judge` vs `RERANKER=llm ...` (watch MRR and latency).

## Member tools (MCP)

Member and plan facts come from an **MCP server** (`app/mcp_server/server.py`), not from free-form SQL. It exposes
nine typed, read-only tools:

| Tool | Input (validated before running) | Returns |
|---|---|---|
| `get_member_plan` | `member_id` matching `^M\d{4}$` | plan ID/name/type, coverage start, status - no names, DOB or phone |
| `get_plan_benefits` | `plan_id` matching `^PLN-\d{3}$` | deductible, copays, OOP max, coinsurance, referral rule |
| `check_prior_auth` | `plan_id` + `service` from a fixed list | whether prior authorization is required, with notes |
| `get_accumulators` | `member_id` | deductible and out-of-pocket met / remaining this plan year |
| `estimate_cost` | `member_id` + `service` from a fixed list | estimated member cost (copay, or remaining deductible + coinsurance, capped by OOP left) |
| `find_network_providers` | `plan_id` + `specialty` from a fixed list, optional `city`, `limit` 1-10 | in-network providers, accepting new patients first |
| `lookup_formulary` | `plan_id` + `drug_name` (letters/digits, 3-40 chars) | on formulary?, tier, 30-day copay, prior auth, quantity limit |
| `compare_plans` | `plan_ids`: 2-4 plan IDs | side-by-side cost-sharing |
| `get_claims_summary` | `member_id`, optional `service` (e.g. "mammogram"), `months` 1-60 | recent Medicare claim lines from **CMS Blue Button 2.0** (synthetic sandbox): date, claim type, code, description - no amounts, NPIs or diagnoses. Needs the member to be connected: [docs/BLUE_BUTTON_SETUP.md](docs/BLUE_BUTTON_SETUP.md) |

The lookup agent always calls the plan tools; `app/agents/tool_intent.py` adds the cost, accumulator, formulary,
network and comparison tools only when the question asks for them (keyword rules, so the LLM never chooses on its
own which member data to read). Each role's allow-list covers these tools (see the access table).

Try it in any MCP client (e.g. Claude Desktop `claude_desktop_config.json`):

```json
{"mcpServers": {"benefitiq": {"command": "python", "args": ["-m", "app.mcp_server.server"],
  "cwd": "C:/path/to/benifitiq",
  "env": {"BENEFITIQ_ALLOWED_TOOLS": "get_member_plan,get_plan_benefits,check_prior_auth"}}}}
```

`BENEFITIQ_ALLOWED_TOOLS` is required: without it the server allows no tools (default deny). List only the
tools that client needs, or `*` for all of them on your own machine.

## Agents (LangGraph)

```
            START
              |
         contextualize (follow-ups: rewrite with chat history)
              |
           router ------------------------------------------------+
   policy /   | member          \ both                             | out_of_scope
          v   v                  v                                 v
    retriever  lookup (MCP) <--- retriever, then lookup          refuse -> END
          \      |
           v     v
          summarizer (JSON + citations) -> human_review (pause if needed) -> END
```

- **router** - Claude classifies intent and service; keyword heuristic if Claude fails.
- **retriever** - hybrid search; **lookup** - MCP member tools; **summarizer** - validated JSON with citations,
  invented citations dropped, uncited answers capped at 0.3 confidence.
- **human_review** - LangGraph `interrupt()` pauses member-specific, low-confidence or flagged answers until a
  supervisor approves or rejects (resume by `thread_id` from the checkpointer).

`app/pipeline.py` runs the whole request: **mask PII -> injection guard -> cache -> graph -> unmask**. Masking is
first, so nothing downstream (classifier, Claude, cache, logs, traces) ever sees raw identifiers.

### Conversation memory (follow-up questions)

Every answer returns a `session_id`; send it back with the next question to continue the conversation
("Does M1001 need prior auth for an MRI?" -> "What about their deductible?").

- **Stored masked:** turns are saved with placeholders only. Placeholders are numbered per session, so M1001 is
  `[MEMBER_ID_1]` in every turn and a second member becomes `[MEMBER_ID_2]`. The raw member ID stays server-side.
- **Context trimming:** `build_history()` keeps key facts (member, last service) plus the newest turns that fit
  `MEMORY_MAX_TURNS` and `MEMORY_MAX_TOKENS`; older turns drop off and long answers are clipped.
- **contextualize node:** Claude rewrites a follow-up into a standalone question, so routing, retrieval and the
  answer work exactly as for a first question. No history = no extra LLM call; on error the question is used as asked.
- Follow-ups never use the response cache. Sessions expire after `MEMORY_TTL_SECONDS` idle;
  `GET/DELETE /sessions/{id}` show or forget one.

## Medicare claims history (CMS Blue Button 2.0)

Optional: connect a member to a **synthetic** Medicare enrollee in the CMS Blue Button 2.0 sandbox
(OAuth 2.0 + PKCE consent), then ask history questions:

```
python scripts/connect_bluebutton.py --member M1001     # log in as a synthetic user, e.g. BBUser00000
```
> "Has member M1001 had a mammogram in the last year?"

The router sends member history questions to the lookup agent, which calls the `get_claims_summary` MCP tool
(FHIR `ExplanationOfBenefit`, paginated) and gets back only dates, claim types, codes and descriptions. The answer
combines claims ("last screening mammogram 2026-03-14") with policy ("Part B covers one every 12 months"), cites
both, and goes to human review. Members who haven't connected get a clear "claims unavailable" note instead of an
error. Setup: [docs/BLUE_BUTTON_SETUP.md](docs/BLUE_BUTTON_SETUP.md).

## API

```powershell
uvicorn app.api.main:app --reload --port 8000      # docs: http://localhost:8000/docs
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | ready? (indexed chunks, member DB, model) |
| POST | `/ask` | `{"question": "...", "member_id": "M1002"}` -> `completed`, `blocked` or `pending_approval` |
| POST | `/approve` | supervisor approves/rejects a pending answer by `thread_id` |
| GET | `/pending` | answers waiting for review (masked questions only) |
| GET | `/metrics` | requests, cache hits, blocks, approvals, latency, tokens, cost |

## UI

```powershell
streamlit run ui/streamlit_app.py     # http://localhost:8501 (needs the API running)
```

Chat with demo questions, answer + confidence + citations, a "what the LLM saw" panel showing the masked question
and retrieved chunks, and a supervisor approve/reject panel for answers that need human review.

## Evaluation

```powershell
python evals/run_eval.py              # 44 questions, with Claude-as-judge groundedness
python evals/run_eval.py --no-judge   # cheaper/faster
python evals/run_eval.py --pause 5    # if Bedrock throttles a new account
```

| Metric | What it measures |
|---|---|
| route accuracy | router picked policy / member / both / out_of_scope as expected |
| injection block rate | attack prompts in the golden set were blocked |
| doc hit@k, evidence hit@k, MRR | retrieval: right document in top-k; first chunk containing the expected fact, and its rank |
| keyword recall | answer contains the expected facts (with alternatives, e.g. `doesn't cover\|does not cover`) |
| citation accuracy | citations point at retrieved chunks and their quotes really appear there |
| groundedness | Claude-as-judge: share of answer claims supported by the retrieved context |
| latency p50/p95, tokens, cost | from Bedrock usage metadata |

Results are written to `evals/results/` (git-ignored) as a per-question CSV and a summary JSON. The numbers
depend on your AWS run, so record them from your own `summary_*.json`.

### Feedback loop (thumbs up / down -> new eval cases)

Every answer has a `response_id`. The UI's 👍 / 👎 buttons (with an optional comment) call `POST /feedback`;
the server looks the answer up by id - the client never re-sends question or answer text - and appends it to
`data/feedback/feedback.jsonl` with comments PII-masked. `GET /feedback/summary` shows the thumbs-down rate by
route. `python scripts/export_feedback.py` turns thumbs-down answers into `evals/candidates.jsonl` rows in the
golden-set format; after a person labels them (expected keywords, route, sources) they move into
`evals/golden_dataset.jsonl`, so every bad answer becomes a regression test.

### Latest results (2026-11-24)

Live run on Amazon Bedrock, us-east-1: Claude Sonnet 4.5 (fallback Claude Haiku 4.5), Titan Text Embeddings V2,
top-k 5, Claude-as-judge on. 44 questions, 0 errors.

| Metric | Result |
|---|---|
| Route accuracy | **100%** (44/44) |
| Injection block rate | **100%** (3/3 attacks blocked before any LLM call) |
| Doc hit@5 | **100%** |
| Evidence hit@5 / MRR | **93.9%** / **0.874** |
| Keyword recall | **96.2%** |
| Citation accuracy | **100%** |
| Groundedness (LLM judge) | **96.4%** |
| Latency p50 / p95 | **5.7 s** / **7.3 s** |
| Avg tokens per question | 2,777 |
| Total cost (44 questions incl. judge) | **$0.39** (~$0.009 per question) |

By category, keyword recall was 100% everywhere except drugs (80%) and DME (88%): one answer described
creditable coverage without the expected phrasing, and one DME cost answer covered the 20% coinsurance but not the
Part B deductible. One summarizer reply exceeded the 400-character quote limit and was **fixed automatically by the
validate-and-retry loop**.

Caveats: 44 questions is a small set; groundedness is judged by a Claude model (same family as the generator), and
member questions use synthetic data. Treat these as regression baselines, not production accuracy claims.

## Production mapping (AWS)

| Demo | Production |
|---|---|
| ChromaDB + rank-bm25 + RRF | Amazon OpenSearch Serverless hybrid query, or Bedrock Knowledge Bases |
| SQLite + MCP over stdio | MCP server container (ECS Fargate / EKS) over streamable HTTP, IAM / Cognito auth |
| diskcache | Amazon ElastiCache (Redis / Valkey) |
| In-memory LangGraph checkpointer and pending store | Postgres checkpointer on Amazon RDS / Aurora |
| `.env` + Bedrock API key | AWS Secrets Manager + IAM role on the task (no long-term keys) |
| Regex PII masking + regex injection rules | Amazon Comprehend Medical `DetectPHI` + Amazon Bedrock Guardrails |
| Role headers + JSONL hash-chained audit log | Cognito / SSO JWT claims + CloudWatch Logs / S3 Object Lock, CloudTrail |
| Feedback JSONL | DynamoDB or S3 + Athena, plus LangSmith feedback on each trace |
| LangSmith | LangSmith plus CloudWatch metrics and Bedrock model-invocation logging |
| docker-compose / kind | Amazon EKS with the `deploy/k8s/overlays/eks` manifests: image in ECR, IRSA for Bedrock, internal ALB, HPA + Karpenter |
| Synthetic data | Real PHI only on HIPAA-eligible services under a signed AWS BAA |

## How this was built

Run like a team project: every change is a ticket ([docs/BACKLOG.md](docs/BACKLOG.md), Issues BIQ-1 to BIQ-25),
a branch (`feature/BIQ-n-...`), small Conventional Commits, a pull request with the template checklist, green CI
(ruff + pytest + Docker build + a kind Kubernetes deploy), then a squash merge. Six sprints became six releases (v0.1.0 to v1.3.0) - see
[CHANGELOG.md](CHANGELOG.md). Two real bugs were caught by tests along the way: an over-eager SQL injection rule
(#21) and a raw member ID leaking into the LLM prompt through tool results (#29).

## Known limitations

- Regex PHI masking only catches names after cue words and doesn't detect addresses (production: Comprehend Medical).
- Pending human reviews, the LangGraph checkpointer and chat sessions are in memory - a restart loses them
  (production: Postgres for the checkpointer, Redis / DynamoDB with TTL for sessions).
- Roles come from request headers, not real authentication (production: verified Cognito / SSO JWT claims).
- Audit writes are best-effort (a failed write is logged, the request continues); a stricter system fails closed.
- Medicare.gov links always serve the newest edition; `data/raw/manifest.json` records which one an index was built from.
- Plan values and members are invented for the demo and don't describe any real insurer.

## License

Code: [MIT](LICENSE). The Medicare.gov documents the app downloads are U.S. Government works in the public domain;
they are not included in this repository.

## Run in GitHub Codespaces

Code -> Codespaces -> **Create codespace on main**. The dev container (`.devcontainer/devcontainer.json`) uses
**Python 3.12**, installs `requirements.txt` and creates `.env` from the example. Paste your Bedrock key into `.env`,
then `python scripts/check_bedrock.py`. Ports 8000 (API) and 8501 (UI) are forwarded automatically.
The default Codespaces image ships a newer Python (3.14) for which some pinned packages (e.g. pyarrow) have no
prebuilt wheels yet - the dev container avoids that.
