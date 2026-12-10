import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Офлайн-режим для всех тестов: ключ не должен использоваться.
os.environ.pop("CLOUDRU_API_KEY", None)


@pytest.fixture(autouse=True)
def _no_llm_key(monkeypatch):
    monkeypatch.delenv("CLOUDRU_API_KEY", raising=False)
