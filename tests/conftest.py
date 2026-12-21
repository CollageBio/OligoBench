"""Pytest configuration for the OligoBench suite."""

from __future__ import annotations


def pytest_addoption(parser) -> None:
    parser.addoption(
        "--snapshot-update",
        action="store_true",
        default=False,
        help="Rewrite the prompt snapshots under tests/prompt_snapshots/ from "
             "what the harness currently sends, instead of asserting against "
             "them. Use when a prompt change is intended -- and regenerate the "
             "paper's appendix in the same commit.",
    )
