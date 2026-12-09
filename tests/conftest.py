"""Shared pytest configuration supporting both --record-mode and --vcr-record."""

from __future__ import annotations

import pytest

RECORD_MODES = ("once", "new_episodes", "none", "all", "rewrite")


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register --vcr-record alias alongside pytest-recording's --record-mode."""
    group = parser.getgroup("recording")
    group.addoption(
        "--vcr-record",
        action="store",
        default=None,
        choices=RECORD_MODES,
        help='Alias for --record-mode (default: "none" for offline CI).',
    )


@pytest.fixture(scope="session")
def record_mode(request: pytest.FixtureRequest) -> str:
    """Resolve VCR record mode from --vcr-record or --record-mode; default to offline 'none'."""
    vcr_record = request.config.getoption("--vcr-record")
    cli_record = request.config.getoption("--record-mode")
    return str(vcr_record or cli_record or "none")
