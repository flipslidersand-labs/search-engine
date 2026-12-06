"""RAG パイプライン: 検索 → プロンプト組み立て → Ollama 生成。"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import httpx

from . import hybrid, query
from .config import load_settings
from .index import Index
from .llm import LLMError, describe_error, LLMResult, Message, OllamaClient

_SYSTEM_PROMPT = """\
あなたは検索エンジンと連携した AI アシスタントです。
提供された参考文書のみを根拠に質問に答えてください。
文書に情報がない場合は「提供された文書には情報が見つかりませんでした」と答えてください。
"""

NO_SOURCES_ANSWER = "提供された文書には情報が見つかりませんでした"

_USER_TEMPLATE = """\
[参考文書]
{context}

[質問]
{question}
"""


@dataclass
class Source:
    path: str
    chunk_index: int
    snippet: str
    score: float


@dataclass
class AskResult:
    answer: str
    sources: list[Source]
    model: str
    latency_ms: int


def ask(
    index: Index,
    question: str,
    *,
    mode: Literal["keyword", "vector", "hybrid"] = "hybrid",
    top_k: int = 5,
    ollama_url: str | None = None,
    model: str | None = None,
) -> AskResult:
    """RAG パイプラインのエントリポイント。

    1. hybrid / keyword / vector 検索で上位 top_k チャンクを取得
    2. チャンクを結合してプロンプトを組み立て
    3. Ollama に送信して回答を生成
    """
    settings = load_settings()
    ollama_url = ollama_url if ollama_url is not None else settings.ollama_url
    model = model if model is not None else settings.ollama_model
    top_k = max(1, min(20, top_k))
    t0 = time.monotonic()

    parsed = query.parse(question)

    try:
        if mode == "keyword":
            hits = index.search(parsed.fts, limit=top_k, filters=parsed.filters)
            sources = [
                Source(path=h.path, chunk_index=h.chunk_index, snippet=h.snippet, score=h.score)
                for h in hits
            ]
        elif mode == "vector":
            hits = index.vector_search(parsed.raw, limit=top_k, filters=parsed.filters)
            sources = [
                Source(path=h.path, chunk_index=h.chunk_index, snippet=h.snippet, score=h.score)
                for h in hits
            ]
        else:
            fused = hybrid.search(index, parsed, limit=top_k)
            sources = [
                Source(
                    path=f.hit.path,
                    chunk_index=f.hit.chunk_index,
                    snippet=f.hit.snippet,
                    score=f.rrf,
                )
                for f in fused
            ]
    except httpx.HTTPError as e:
        # RemoteEmbedder 経由のベクトル検索失敗も LLMError に統一する
        raise LLMError(describe_error(e)) from e

    if not sources:
        return AskResult(
            answer=NO_SOURCES_ANSWER,
            sources=[],
            model=model,
            latency_ms=int((time.monotonic() - t0) * 1000),
        )

    context = "\n\n---\n\n".join(f"[{i + 1}] {s.path}\n{s.snippet}" for i, s in enumerate(sources))

    client = OllamaClient(base_url=ollama_url, model=model)
    result: LLMResult = client.chat(
        [
            Message(role="system", content=_SYSTEM_PROMPT),
            Message(role="user", content=_USER_TEMPLATE.format(context=context, question=question)),
        ]
    )

    latency_ms = int((time.monotonic() - t0) * 1000)
    return AskResult(
        answer=result.content,
        sources=sources,
        model=result.model,
        latency_ms=latency_ms,
    )
