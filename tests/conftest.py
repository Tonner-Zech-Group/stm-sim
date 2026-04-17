"""Shared test fixtures."""

from pathlib import Path

import pytest

TEST_DATA = Path(__file__).parent / "test_data"


@pytest.fixture
def ldos_cube_path():
    """Path to the graphene LDOS test cube file."""
    return TEST_DATA / "LDOS.cube"


@pytest.fixture
def tape41_path():
    """Path to the graphene TAPE41 test file."""
    return TEST_DATA / "TAPE41"
