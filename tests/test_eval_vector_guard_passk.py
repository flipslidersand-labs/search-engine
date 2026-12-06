"""scripts/eval_vector_guard_passk.py の単体テスト (#110)。埋め込みはモック、通信なし。"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from scripts import eval_vector_guard_passk as ev


class FakeEmbedder:
    """単語ごとの安定ハッシュ bag-of-words。呼び出し回数を記録する。"""

    dim = 64

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts, mode="index"):
        self.calls += 1
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.split():
                h = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=4).digest(), "big")
                out[i, h % self.dim] += 1.0
        return out


def _corpus(tmp_path, n=3):
    root = tmp_path / "corpus"
    root.mkdir()
    for i in range(n):
        (root / f"d{i}.md").write_text(f"topic{i} alpha{i} beta{i} gamma{i}\n", encoding="utf-8")
    return root


def _queries(tmp_path, count, n=3):
    f = tmp_path / "q.jsonl"
    lines = [
        json.dumps({"query": f"alpha{i % n} topic{i % n}", "path": f"d{i % n}.md"})
        for i in range(count)
    ]
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f


def test_evaluate_same_queries_both_conditions(tmp_path):
    docs = ev.load_corpus(_corpus(tmp_path))
    qs = ev.load_queries(_queries(tmp_path, 6))
    r = ev.evaluate(FakeEmbedder(), docs, qs, k=1)
    assert r["queries"] == 6
    assert r["pass_base"] == 1.0 and r["pass_guard"] == 1.0
    assert r["passed"] is True


def test_guard_splits_long_chunk(tmp_path):
    long_text = " ".join(f"w{i}" for i in range(5000))
    base = ev.build_chunks({"a.md": long_text}, guard=False, budget=440)
    guard = ev.build_chunks({"a.md": long_text}, guard=True, budget=440)
    assert len(guard) >= len(base)


def test_judgement_fixed_threshold():
    docs = {"a.md": "x y z"}
    r = ev.evaluate(FakeEmbedder(), docs, [("x", "a.md")], k=1, max_drop=0.02)
    assert r["passed"]
    assert ev.MAX_PASS_DROP == 0.02 and ev.MIN_QUERIES == 100 and ev.K == 5


def test_main_refuses_when_too_few_queries(tmp_path, capsys):
    emb = FakeEmbedder()
    rc = ev.main(
        ["--corpus", str(_corpus(tmp_path)), "--queries", str(_queries(tmp_path, 5))],
        embedder=emb,
    )
    assert rc == 2
    assert emb.calls == 0
    assert "クエリ数: 5" in capsys.readouterr().out


def test_main_dry_run_counts_without_embedding(tmp_path, capsys):
    emb = FakeEmbedder()
    rc = ev.main(
        [
            "--corpus",
            str(_corpus(tmp_path)),
            "--queries",
            str(_queries(tmp_path, 100)),
            "--dry-run",
        ],
        embedder=emb,
    )
    assert rc == 0
    assert emb.calls == 0
    assert "クエリ数: 100" in capsys.readouterr().out


def test_main_full_run_passes(tmp_path, capsys):
    rc = ev.main(
        ["--corpus", str(_corpus(tmp_path)), "--queries", str(_queries(tmp_path, 100)), "--k", "1"],
        embedder=FakeEmbedder(),
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "[ガードなし]" in out and "[ガードあり]" in out and "合格" in out


def test_main_missing_path_is_error(tmp_path):
    f = tmp_path / "q.jsonl"
    f.write_text(json.dumps({"query": "q", "path": "nope.md"}) + "\n", encoding="utf-8")
    assert ev.main(["--corpus", str(_corpus(tmp_path)), "--queries", str(f)]) == 1


def test_main_requires_embedding_url(tmp_path, monkeypatch):
    monkeypatch.delenv("EMBEDDING_URL", raising=False)
    rc = ev.main(["--corpus", str(_corpus(tmp_path)), "--queries", str(_queries(tmp_path, 100))])
    assert rc == 1
