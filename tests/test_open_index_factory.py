"""#140: server / mcp_server / cli が共通ファクトリで同じ設定の Index を作る回帰テスト。"""

from __future__ import annotations

import argparse

import pytest

from searchengine import cli, config, mcp_server, server
from searchengine import search as search_mod


@pytest.mark.parametrize(
    "val,expected", [("1", True), ("true", True), ("YES", True), ("", False), ("0", False)]
)
def test_contextual_prefix_env_parsing(monkeypatch, val, expected):
    monkeypatch.setenv("SEARCH_ENGINE_CONTEXTUAL_PREFIX", val)
    assert config.contextual_prefix_enabled() is expected


def test_open_index_honors_prefix_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SEARCH_ENGINE_CONTEXTUAL_PREFIX", "1")
    with config.open_index(str(tmp_path / "a.db")) as idx:
        assert idx.use_contextual_prefix is True
    monkeypatch.delenv("SEARCH_ENGINE_CONTEXTUAL_PREFIX")
    with config.open_index(str(tmp_path / "b.db")) as idx:
        assert idx.use_contextual_prefix is False


def test_all_entrypoints_share_prefix_setting(monkeypatch, tmp_path):
    monkeypatch.setenv("SEARCH_ENGINE_CONTEXTUAL_PREFIX", "true")
    db = str(tmp_path / "t.db")
    monkeypatch.setattr(server, "_DB_PATH", db)
    monkeypatch.setattr(mcp_server, "_DB_PATH", db)
    with server._open_index() as a, mcp_server._open_index() as b:
        assert a.use_contextual_prefix is True
        assert b.use_contextual_prefix is True
    c = cli._make_index(argparse.Namespace(db=db), want_vector=False)
    try:
        assert c.use_contextual_prefix is True
    finally:
        c.close()


def test_load_settings_reads_env_at_call_time(monkeypatch):
    monkeypatch.delenv("SEARCH_DB", raising=False)
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    assert config.load_settings() == config.Settings()
    monkeypatch.setenv("SEARCH_DB", "x.db")
    monkeypatch.setenv("OLLAMA_URL", "http://o:1")
    monkeypatch.setenv("OLLAMA_MODEL", "m:1")
    s = config.load_settings()
    assert (s.db_path, s.ollama_url, s.ollama_model) == ("x.db", "http://o:1", "m:1")


def test_rag_ask_resolves_ollama_defaults_at_call_time(monkeypatch, tmp_path):
    from searchengine import rag
    from searchengine.index import Index

    seen = {}

    class _Client:
        def __init__(self, base_url, model):
            seen["url"], seen["model"] = base_url, model

        def chat(self, messages):
            raise RuntimeError("stop")

    monkeypatch.setenv("OLLAMA_URL", "http://late:9")
    monkeypatch.setenv("OLLAMA_MODEL", "late:model")
    monkeypatch.setattr(rag, "OllamaClient", _Client)
    monkeypatch.setattr(search_mod.hybrid, "search", lambda *a, **k: [_Fused()])
    with Index(str(tmp_path / "r.db")) as idx, pytest.raises(RuntimeError):
        rag.ask(idx, "q", mode="hybrid")
    assert seen == {"url": "http://late:9", "model": "late:model"}


class _Hit:
    path, chunk_index, snippet = "p", 0, "s"


class _Fused:
    hit = _Hit()
    rrf = 1.0
