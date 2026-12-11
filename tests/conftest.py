import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Офлайн-режим для всех тестов: ключ не должен использоваться.
# Пустая строка блокирует и load_env_file() (не перезаписывает существующий ключ)
# и проверки truthiness в core.llm.
os.environ["CLOUDRU_API_KEY"] = ""


@pytest.fixture(autouse=True)
def _no_llm_key(monkeypatch):
    monkeypatch.setenv("CLOUDRU_API_KEY", "")
