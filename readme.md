# AI Agent Release Gate (`ai-agent-release-gate`)

A production-grade reference architecture demonstrating **deterministic CI/CD release gating**, **automated LLM evaluation pipelines**, and **tail-latency chaos resilience** for non-deterministic AI agents.

Built to solve three core production bottlenecks in AI-native systems:
1. **Silent model & prompt drift** breaking structured tool-calling and RAG accuracy.
2. **Expensive, flaky CI runs** caused by hitting live LLM endpoints on every pull request.
3. **Cascading worker & queue failures** triggered by 15–45s upstream inference tail latency and HTTP 429 rate limits.

---

## Architecture Overview

```text
ai-agent-release-gate/
├── app/                          # Sample System Under Test (SUT)
│   ├── agent.py                  # Multi-step RAG + tool-calling Python agent
│   ├── schemas.py                # Strict Pydantic v2 input/output contracts
│   └── resilience.py             # Circuit breaker, bounded retries, & timeout guards
├── tests/
│   ├── deterministic/            # Layer 1: Zero-token offline replay tests
│   │   ├── cassettes/            # Scrubbed vcrpy HTTP recordings (no PII/secrets)
│   │   └── test_agent_replay.py  # Pytest suite asserting tool selection & schemas
│   ├── evals/                    # Layer 2: Tiered LLM quality & RAG metrics
│   │   ├── golden_dataset.json   # Human-verified input/context/expected trajectories
│   │   └── test_rag_quality.py   # DeepEval / Promptfoo faithfulness & recall gates
│   └── chaos/                    # Layer 3: Infrastructure fault & latency drills
│       ├── toxiproxy.json        # Simulated 25s upstream stall & packet-drop rules
│       └── locustfile.py         # Load test validating queue backpressure & fallbacks
├── .github/workflows/
│   └── release-gate.yml          # Automated PR block on accuracy, latency, or cost regression
├── docker-compose.yml            # Local stack: App + Vector DB + Toxiproxy + Langfuse
├── pyproject.toml                # Dependencies (pytest, pydantic, deepeval, vcrpy, locust)
└── README.md
```

---

## Release Gate Policy (Pass/Fail Thresholds)

Every pull request must clear automated quality, latency, and cost assertions before merge:

| Gate Layer | Execution Cadence | Tooling | Blocking Threshold |
| :--- | :--- | :--- | :--- |
| **Schema & Tool Contracts** | Every PR (Offline) | `pytest` + `Pydantic` + `vcrpy` | `100%` valid JSON schemas & deterministic tool calls |
| **RAG & Faithfulness Eval** | Every PR / Nightly | `DeepEval` / `Promptfoo` | Faithfulness `>= 0.90`, Context Recall `>= 0.85` |
| **Token Cost & Latency** | Every PR | `pytest` custom assertions | `p95` latency `<= 2.5s` (mocked) / cost drift `<= +10%` |
| **Upstream Stall Resilience** | Pre-Release / Staging | `Toxiproxy` + `Locust` | `0` unhandled 500s or worker pool deadlocks under 25s stall |

---

## Quickstart (Local Environment)

> For a complete walkthrough of the System Under Test, test harness internals, report inspection, and troubleshooting, see the **[User Guide](docs/USER_GUIDE.md)**.

### 1. Prerequisites
- Python `3.11+` (via `uv` or `venv`)
- Docker & Docker Compose
- OpenAI / Anthropic / Gemini API key (only needed when recording new cassettes or running live evals)

### 2. Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

### 3. Run Layer 1: Deterministic Replay Suite (Zero API Cost)
```bash
pytest tests/deterministic -v
```

### 4. Run Layer 2: LLM Evaluation Gate
```bash
deepeval test run tests/evals/test_rag_quality.py
```

### 5. Run Layer 3: Chaos & Tail-Latency Drill
```bash
docker compose up -d toxiproxy app
locust -f tests/chaos/locustfile.py --headless -u 25 -r 5 -t 60s
```

---

## Antigravity IDE Build Plan (Step-by-Step)

Keep Antigravity in **Review-driven** mode so you approve every architectural Artifact and test threshold before code is written.

### Milestone 1: System Under Test & Strict Contracts
> **Prompt for Antigravity Agent:**
> "Create `pyproject.toml`, `app/schemas.py`, `app/resilience.py`, and `app/agent.py`. Build a clean, minimal Python customer-operations RAG + tool-calling agent (using FastAPI and Pydantic v2) that answers policy questions from local markdown docs and calls two mock internal tools (`lookup_order_status` and `issue_credit`). Enforce strict Pydantic structured outputs and bounded exponential backoff with a circuit breaker in `resilience.py`. Generate an implementation plan Artifact first for my review."

### Milestone 2: Deterministic Cassette Replay Harness
> **Prompt for Antigravity Agent:**
> "Build `tests/deterministic/test_agent_replay.py` using `pytest` and `vcrpy` (`pytest-recording`). Configure custom request matchers that ignore volatile headers and timestamps, plus a `before_record_response` scrubber that strips API keys and emails. Include sample recorded cassettes so `pytest tests/deterministic` passes completely offline without network access."

### Milestone 3: Tiered LLM Evaluation & Golden Dataset
> **Prompt for Antigravity Agent:**
> "Create `tests/evals/golden_dataset.json` with 15 realistic test cases—including 5 adversarial edge cases (missing context, prompt injection attempt, ambiguous order ID, out-of-policy refund request, and conflicting policy docs). Write `tests/evals/test_rag_quality.py` using `DeepEval` to assert faithfulness >= 0.90, answer relevancy >= 0.85, and strict tool-call argument accuracy."

### Milestone 4: Chaos Proxy & CI/CD Release Gate
> **Prompt for Antigravity Agent:**
> "Create `docker-compose.yml` with `toxiproxy` sitting between the FastAPI app and upstream LLM endpoints. Write `tests/chaos/locustfile.py` to simulate 25 concurrent users while Toxiproxy injects a 25-second latency spike and HTTP 429 rate-limit errors, asserting graceful fallback responses without worker exhaustion. Finally, create `.github/workflows/release-gate.yml` to run deterministic tests on every push and eval gates on pull requests."

---

## Engineering Principles Enforced Here
- **Never let an agent grade its own homework:** Adversarial test cases in `golden_dataset.json` are authored manually to expose failure modes rather than generated from the same prompt as the app.
- **IDE-agnostic execution:** Built in Antigravity IDE for rapid multi-file scaffolding, but 100% runnable via standard CLI (`pytest`, `docker compose`, GitHub Actions) in any client environment.