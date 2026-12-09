# AGENTS.md

## Project Goal
Build `ai-agent-release-gate` following the architecture and 4-milestone plan in `README.md`.

## Environment & Tooling
- Python 3.11+ using `uv` or standard `venv` (`.venv`).
- Package configuration in `pyproject.toml` (use FastAPI, Pydantic v2, pytest, pytest-recording / vcrpy, deepeval, locust).
- Container orchestration via `docker compose` (v2 syntax, not `docker-compose`).

## Mandatory Agent Rules
1. **Plan Before Coding:** Always produce an implementation plan Artifact and wait for review before creating or modifying files.
2. **No Self-Grading on Adversarial Tests:** Never auto-generate adversarial golden test inputs from the same prompt or context used to build `app/agent.py`. Ask the user to review or supply edge-case assertions.
3. **Strict Typing & Contracts:** Enforce Python type hints on all functions and Pydantic v2 models for all agent inputs, tool payloads, and structured outputs.
4. **Offline-First CI:** Tests in `tests/deterministic/` must run with zero network calls (`--vcr-record=none`). Scrub all API keys, authorization headers, and emails before saving cassettes.
5. **Safe Terminal Execution:** Never commit `.env` files, expose API keys in logs, or run destructive filesystem commands without explicit approval.
6. **Verify Before Done:** Run `pytest` on every modified test suite and show the terminal output before marking a milestone complete.