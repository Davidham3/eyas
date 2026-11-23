"""Shared pytest fixtures for the test suite.

Plain helpers live in ``tests/support/engine.py``; this file keeps fixtures
only — pytest collects conftest per-directory, so anything non-fixture here
would be imported by every test session regardless of topic.
"""

from __future__ import annotations
