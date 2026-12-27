# search-engine

Release type: `service`

BM25 + Vector Hybrid Search + RAG (Retrieval-Augmented Generation) REST API.

Combines SQLite FTS5 keyword search with [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) vector search via RRF (Reciprocal Rank Fusion), and provides natural language Q&A through Ollama integration. Can also be called directly from Claude Code as an MCP server.

BM25 + ベクトル ハイブリッド検索 + RAG（Retrieval-Augmented Generation）REST API。

SQLite FTS5 によるキーワード検索と [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) によるベクトル検索を RRF（Reciprocal Rank Fusion）で統合し、Ollama 連携で自然言語 Q&A を提供する。MCP サーバーとして Claude Code から直接呼び出すことも可能。

---

## Status / 現状

- Updated / 更新日: 2026-12-27
- Stage / 段階: Keyword, vector and hybrid search and question answering work from the CLI, HTTP and MCP. Current work removes the differences between these entry points and fixes bugs. / キーワード・ベクトル・ハイブリッド検索と質問応答が、CLI・HTTP・MCP から使える。今は入口ごとの差をなくす整理と不具合の修正が中心。
- Next / 次にやること: Pass the original chunk text to question answering, rebuild vectors when the embedding model changes, and decide whether to connect or remove Qdrant (#168). / 質問応答にチャンクの原文を渡す。埋め込みの種類が変わったときにベクトルを作り直す。Qdrant をつなぐか外すかを決める(#168)。

## Analysis / 分析

- [Analysis](docs/analysis.md) (Japanese): guidelines for changes, assessment, and improvements / 改修の指針・観点別の評価・改善点
- [Metrics](docs/metrics.csv): weekly commits, pull requests, and issues / 週ごとのコミット・PR・Issue など

## Architecture / アーキテクチャ

```
┌─────────────────────────────────────────────────────────┐
│  Client (curl / Claude Code MCP / Browser)              │
└──────────────┬──────────────────────────────────────────┘
               │ HTTP
┌──────────────▼──────────────────────────────────────────┐
│  FastAPI (server.py)                                    │
│  POST /index   GET /search   POST /ask   GET /metrics   │
└──┬────────────┬────────────────────┬────────────────────┘
   │            │                    │
   ▼            ▼                    ▼
ingest.py    index.py            rag.py
              │  ├─ FTS5 (BM25)   │  ├─ ask()
              │  ├─ vector_store  │  └─ OllamaClient
              │  └─ hybrid (RRF)  │
              ▼                   ▼
          embedder.py         llm.py
          ├─ RemoteEmbedder ──▶ embedding-service:9092 (e5-base dim=768)
          └─ Embedder (fallback: ST / hash)

Storage: SQLite (FTS5 + BLOB vectors) / Qdrant (optional)
```

---

## Features / 実装済み機能

| Phase | Feature / 機能 | Implementation / 実装 |
| ----- | -------------- | --------------------- |
| 1 | BM25 keyword search (FTS5) / BM25 キーワード検索 | `index.py`, `query.py` |
| 2 | Vector search + RRF hybrid / ベクトル検索 + RRF ハイブリッド | `embedder.py`, `hybrid.py` |
| 3 | REST API server / REST API サーバー | `server.py` (FastAPI) |
| 4 | RAG — `/ask` + Ollama / `/ask` エンドポイント + Ollama 連携 | `rag.py`, `llm.py` |
| 5 | Qdrant backend + migration / Qdrant バックエンド + 移行スクリプト | `vector_store.py`, `scripts/migrate_to_qdrant.py` |
| 6 | RemoteEmbedder (e5-base) | `embedder.py` |
| 7 | MCP server (Claude Code) / MCP サーバー | `mcp_server.py` |
| 8 | Prometheus metrics / Prometheus メトリクス `/metrics` | `metrics.py` |

---

## Design decisions / 設計判断（ADR）

- [RRF for hybrid search](docs/adr/ADR-001-rrf-for-hybrid-search.md) — 統合に RRF（k=60）
- [Vector store abstraction](docs/adr/ADR-002-vector-store-abstraction.md) — SQLite と Qdrant を切り替え可能に
- [`ALLOWED_INDEX_DIRS` required](docs/adr/ADR-003-allowed-index-dirs-required.md) — `/index` の許可ディレクトリを必須に

---

## Quick Start / クイックスタート

```bash
pip install -r requirements.txt

# Optional features (Qdrant / Excel / Google Sheets / fugashi) / 任意機能
pip install -r requirements-optional.txt

# Keyword index only / キーワードのみ
python3 -m searchengine.cli index ./sample_docs --db search.db

# With vector index / ベクトル索引も同時構築
EMBEDDING_URL=http://<embedding-host>:9092 \
  python3 -m searchengine.cli index ./sample_docs --db search.db --vector

# Start server / サーバー起動
cp .env.example .env
uvicorn searchengine.server:app --reload --port 8000 --env-file .env
```

---

## API Reference / API リファレンス

All endpoints except `/health`, `/metrics` and `/` (the static Web UI HTML, which contains no data or key) require the `X-API-Key` header. If `API_KEY` is unset, they fail closed (401) unless `ALLOW_NO_AUTH=1` is set (local development only). `/health` and `/metrics` are unauthenticated by design: do not expose them publicly; restrict them at the network/reverse-proxy level.
`/health`・`/metrics`・`/`(Web UI の静的 HTML。データとキーは含まない)以外は `X-API-Key` ヘッダーで認証。`API_KEY` 未設定時は fail-closed（401）で、`ALLOW_NO_AUTH=1` を明示した場合のみ無認証で動作（ローカル開発専用）。`/health`・`/metrics` は意図的に無認証のため、公開せずネットワーク/リバースプロキシで制限すること。

### `POST /index` — Index documents / ドキュメントをインデックス

```bash
curl -X POST http://localhost:8000/index \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"path": "/path/to/docs", "vector": true}'
```

### `GET /search` — Search / 検索

```bash
curl "http://localhost:8000/search?q=RAG+search&mode=hybrid&n=5" \
  -H "X-API-Key: $API_KEY"
```

| Parameter / パラメータ | Type / 型 | Default | Description / 説明 |
| ---------------------- | --------- | ------- | ------------------ |
| `q` | string | required / 必須 | Search query / 検索クエリ |
| `mode` | keyword\|vector\|hybrid | `keyword` | Search mode / 検索モード |
| `n` | int (1-100) | `10` | Result count / 取得件数 |

### `POST /ask` — RAG answer generation / RAG 回答生成

```bash
curl -X POST http://localhost:8000/ask \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RRF?", "mode": "hybrid", "top_k": 5}'
```

### `GET /metrics` — Prometheus metrics / Prometheus メトリクス

No auth required. Returns `search_requests_total`, `search_latency_seconds`, etc.
認証不要。`search_requests_total`、`search_latency_seconds` などを返す。

---

## Environment Variables / 環境変数

| Variable / 変数 | Default / デフォルト | Description / 説明 |
| --------------- | -------------------- | ------------------ |
| `SEARCH_DB` | `search.db` | SQLite DB path / SQLite DB パス |
| `API_KEY` | (unset = 401 / 未設定=401) | Auth key / 認証キー |
| `ALLOW_NO_AUTH` | (unset) | `1` allows running without `API_KEY` (dev only) / `API_KEY` なし動作を許可（開発専用） |
| `ALLOWED_INDEX_DIRS` | (required / 必須) | Allowed dirs for `/index` / `/index` 許可ディレクトリ |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Model for RAG |
| `EMBEDDING_URL` | (unset = local fallback) | RemoteEmbedder endpoint |
| `QDRANT_URL` | (unset = SQLite) | Qdrant server URL |
| `QDRANT_COLLECTION` | `search-engine-docs` | Qdrant collection |
| `QDRANT_VECTOR_SIZE` | `768` | Qdrant vector size; precedence: explicit argument (`embedder.dim`) > this variable > 768 / Qdrant ベクトル次元。優先順位: 引数（`embedder.dim`）> 本変数 > 768 |
| `EMBEDDING_COLLECTION` | `search-engine` | RemoteEmbedder collection |
| `EMBEDDING_API_KEY` | (unset) | RemoteEmbedder API key |
| `SCHEMA_DB` | `schemas.db` | schema_gen DB path / schema_gen DB パス |
| `ALLOWED_OLLAMA_HOSTS` | (unset = override denied) | Comma-separated hosts allowed for `ollama_url` override / `ollama_url` 上書き許可ホスト |
| `SEARCH_ENGINE_CONTEXTUAL_PREFIX` | (unset) | Enable contextual prefix indexing / コンテキスト付与 |
| `DISCORD_WEBHOOK_COMPLETION` | (unset) | Discord completion webhook (optional) |
| `DISCORD_WEBHOOK_ERRORS` | (unset) | Discord error webhook (optional) |
| `GOOGLE_APPLICATION_CREDENTIALS` | (unset) | Service account JSON path for Sheets / Sheets 用認証 JSON |

---

## MCP Server / MCP サーバー（Claude Code 連携）

Setup details: [docs/mcp-setup.md](docs/mcp-setup.md) / 設定の詳細は [docs/mcp-setup.md](docs/mcp-setup.md) を参照。

```json
{
  "mcpServers": {
    "search-engine": {
      "type": "stdio",
      "command": "python3",
      "args": ["-m", "searchengine.mcp_server"],
      "cwd": "/path/to/search-engine",
      "env": {
        "SEARCH_DB": "/path/to/search.db",
        "OLLAMA_URL": "http://localhost:11434"
      }
    }
  }
}
```

---

## Dependency lock / 依存の固定

Dockerfile と CI は `requirements.lock.txt` から install する（pytest・pytest-cov は CI で別途追加）。
`requirements.txt` を変えたら lock を再生成する:

```bash
pip-compile --no-index --output-file=requirements.lock.txt requirements.txt
```

## Tests / テスト

```bash
python3 -m pytest tests/ -q
```

Tests live in `tests/`; CI runs them on every PR. / テストは `tests/` にあり、CI が PR ごとに実行する。

## Changelog / 変更履歴

See [CHANGELOG.md](CHANGELOG.md). / [CHANGELOG.md](CHANGELOG.md) を参照。
