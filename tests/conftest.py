import os

import pytest


@pytest.fixture(autouse=True, scope="session")
def disable_langsmith():
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
