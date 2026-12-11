"""Unit tests for check_models.py: ping reports OK with the reply, or FAIL with the error, never raising.
Uses the offline fake client, so no Bedrock calls.

Run:  python -m pytest tests/llm_experimentation/unit/test_check_models.py
"""

from dataclasses import replace

import check_models
import helpers  # noqa: F401  (puts llm_experimentation/ on sys.path)
from llm_cluster.llm import MODELS

TEXT_ONLY = replace(MODELS["fake"], supports_images=False)      # no image file needed


def test_ping_ok():
    assert check_models.ping(TEXT_ONLY, "us-east-2", dry_run=True).startswith("OK")


def test_ping_reports_errors_instead_of_raising(monkeypatch):
    class Broken:
        def __init__(self, spec):
            pass

        def complete(self, *args, **kwargs):
            raise PermissionError("model not enabled")

    monkeypatch.setattr(check_models, "FakeClient", Broken)
    assert check_models.ping(TEXT_ONLY, "us-east-2", dry_run=True) == "FAIL  PermissionError: model not enabled"
