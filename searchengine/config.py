"""設定読み取りと Index 生成の共通ファクトリ（#140）。

server / mcp_server / cli が同じ設定（contextual prefix・embedder）で Index を作るための
単一の入口。環境変数は呼び出し時に読む（import 時評価をしないのでテストで monkeypatch しやすい）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .index import Index

_TRUTHY = ("1", "true", "yes")


@dataclass(frozen=True)
class Settings:
    """環境変数から読む共通設定。`load_settings()` が呼び出し時に 1 回読む。"""

    db_path: str = "search.db"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    contextual_prefix: bool = False


def load_settings() -> Settings:
    """現在の環境変数から Settings を作る（import 時には評価しない）。"""
    return Settings(
        db_path=os.environ.get("SEARCH_DB", "search.db"),
        ollama_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
        ollama_model=os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"),
        contextual_prefix=os.environ.get("SEARCH_ENGINE_CONTEXTUAL_PREFIX", "").lower() in _TRUTHY,
    )


def contextual_prefix_enabled() -> bool:
    """SEARCH_ENGINE_CONTEXTUAL_PREFIX が真値かを返す。"""
    return load_settings().contextual_prefix


def open_index(db: str, want_vector: bool = False) -> Index:
    """全入口共通の Index ファクトリ。"""
    embedder = None
    if want_vector:
        from .embedder import create_embedder  # numpy 依存。必要時のみ import

        embedder = create_embedder()
    return Index(db, embedder=embedder, use_contextual_prefix=contextual_prefix_enabled())
