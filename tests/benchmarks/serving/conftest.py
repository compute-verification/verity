"""Optional local inputs for serving tests."""
from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption("--glm53-tokenizer", type=Path, help="Pinned GLM-5.3 tokenizer.json for prompt round trips")


@pytest.fixture(scope="session")
def glm53_tokenizer(pytestconfig):
    path = pytestconfig.getoption("--glm53-tokenizer")
    if path is None:
        pytest.skip("Pass --glm53-tokenizer to run GLM-5.3 prompt round trips")
    return path
