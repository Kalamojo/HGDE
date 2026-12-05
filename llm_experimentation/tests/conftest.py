<<<<<<< HEAD
"""Fixtures shared by tests/unit and tests/integration."""
=======
"""Fixtures shared by tests/unit and tests/integration, found automatically by pytest:

    toy_sel          a fresh 30-item synthetic Selection (helpers.make_toy_sel), no database needed
    needs_real_data  skips a test when the Pokémon data folder is missing

Also puts this folder on sys.path, so tests can `import helpers`.
"""
>>>>>>> main

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))      # so tests can `import helpers`

import helpers  # noqa: E402


@pytest.fixture
def toy_sel(tmp_path_factory):
    """A fresh 30-item synthetic Selection (see helpers.make_toy_sel)."""
    return helpers.make_toy_sel(tmp_path_factory.getbasetemp())


@pytest.fixture
def needs_real_data():
    """Skip the test when the Pokémon data folder is missing."""
    if not (helpers.REPO_ROOT / "data" / "pokemon_db").exists():
        pytest.skip("Pokémon data folder not present")
