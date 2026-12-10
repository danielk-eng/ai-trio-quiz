"""Точка входа: python -m apps.quiz"""

from __future__ import annotations

import os

import uvicorn

from core.env import load_env_file


def main() -> None:
    load_env_file()
    host = os.environ.get("QUIZ_HOST", "127.0.0.1")
    port = int(os.environ.get("QUIZ_PORT", "8002"))
    uvicorn.run("apps.quiz.app:create_app", host=host, port=port,
                factory=True)


if __name__ == "__main__":
    main()
