#!/usr/bin/env python3
"""P2 检索：稠密召回 + BM25 稀疏召回 + 手写 RRF 融合。

为什么手写 RRF 而不是用框架：
  1. 公式就三行，封装只会让调参时看不见发生了什么；
  2. 面试问「你为什么用 RRF 不用加权求和」时，能直接指着代码讲。

分词是本模块最容易被低估的部分。技术文档里「标识符」和「中文」是两种语言：
  - `tikv_gc_life_time` 必须**整体保留**，否则 BM25 永远匹配不上；
    同时按 `_`/`.`/`-` 和驼峰拆出子词，让「life time」也能命中；
  - 中文用 jieba 的搜索模式；没有 jieba 时退化为字符 bigram（索引会涨 3 倍，仅作兜底）。
两侧必须用同一个 tokenizer，否则 BM25 直接失效。

用法（库内调用）：
  from retrieve import HybridRetriever
  r = HybridRetriever()
  hits = r.search("Pod 驱逐的触发条件", k=5)
"""
from __future__ import annotations

import json
import os
import pickle
import re
import sys

try:
    import jieba
    jieba.setLogLevel(20)
    HAVE_JIEBA = True
except ImportError:                                  # pragma: no cover
    HAVE_JIEBA = False

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*")
CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
CAMEL = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")
SPLIT_IDENT = re.compile(r"[_.\-/]")

# 只留虚词。技术词、「如何」「为什么」这类意图词都要保留：
# 它们的 IDF 本来就很低，砍掉反而丢掉查询意图。
STOPWORDS = {
    "的", "了", "和", "与", "或", "是", "在", "有", "为", "对", "从", "到", "把",
    "被", "而", "也", "就", "都", "还", "这", "那", "个", "中", "上", "下", "里",
    "一个", "可以", "我们", "你们", "他们", "它", "其", "之", "以", "及", "等",
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are",
}


def tokenize(text: str) -> list[str]:
    """标识符整体保留 + 拆子词；中文走 jieba。两侧共用这一个函数。"""
    tokens: list[str] = []
    for m in IDENT.finditer(text):
        word = m.group(0)
        low = word.lower()
        tokens.append(low)
        parts = [p for p in SPLIT_IDENT.split(word) if p]
        if len(parts) > 1:
            tokens.extend(p.lower() for p in parts)
        if any(c.isupper() for c in word[1:]):
            tokens.extend(p.lower() for p in CAMEL.findall(word))

    for run in CJK_RUN.findall(text):
        if HAVE_JIEBA:
            tokens.extend(w for w in jieba.cut_for_search(run) if w.strip())
        else:
            tokens.extend(run[i: i + 2] for i in range(len(run) - 1))

    return [t for t in tokens if t and t not in STOPWORDS]


def rrf_fuse(ranked_lists: list[list[str]], k: int = 60,
             weights: list[float] | None = None) -> dict[str, float]:
    """score(d) = Σ w_i / (k + rank_i(d))，rank 从 1 开始。"""
    weights = weights or [1.0] * len(ranked_lists)
    fused: dict[str, float] = {}
    for ranked, w in zip(ranked_lists, weights, strict=True):
        for rank, cid in enumerate(ranked, start=1):
            fused[cid] = fused.get(cid, 0.0) + w / (k + rank)
    return fused


class HybridRetriever:
    def __init__(self, chunks_path: str = "data/02_chunks/chunks_v1.jsonl",
                 chroma_dir: str = "data/03_index/chroma_v1",
                 collection: str = "docs_v1",
                 bm25_cache: str = "data/03_index/bm25_tokens_v1.pkl",
                 model_id: str = "BAAI/bge-m3",
                 device: str | None = None) -> None:
        self.chunks_path = chunks_path
        self.chunks: dict[str, dict] = {}
        with open(chunks_path, "r", encoding="utf-8") as fh:
            for line in fh:
                c = json.loads(line)
                self.chunks[c["chunk_id"]] = c

        self.chunk_ids = list(self.chunks.keys())
        self._bm25 = None
        self.bm25_cache = bm25_cache
        self.chroma_dir = chroma_dir
        self.collection = collection
        self.model_id = model_id
        self.device = device

        self._coll = None
        self._tok = None
        self._model = None

    # ---------------------------------------------------------------- BM25
    def _load_tokens(self) -> list[list[str]]:
        if os.path.exists(self.bm25_cache):
            with open(self.bm25_cache, "rb") as fh:
                data = pickle.load(fh)
            if data.get("version") == 1 and data.get("ids") == self.chunk_ids:
                return data["tokens"]
            print("[bm25] 缓存与当前 chunks 不一致，重建", file=sys.stderr)

        print(f"[bm25] 分词 {len(self.chunk_ids)} 条…", file=sys.stderr)
        tokens = [tokenize(self.chunks[cid]["text"]) for cid in self.chunk_ids]
        os.makedirs(os.path.dirname(self.bm25_cache) or ".", exist_ok=True)
        with open(self.bm25_cache, "wb") as fh:
            pickle.dump({"version": 1, "ids": self.chunk_ids, "tokens": tokens}, fh)
        return tokens

    @property
    def bm25(self):
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi
            self._bm25 = BM25Okapi(self._load_tokens())
        return self._bm25

    # ---------------------------------------------------------------- dense
    def _ensure_dense(self):
        if self._coll is not None:
            return
        import chromadb
        client = chromadb.PersistentClient(path=self.chroma_dir)
        self._coll = client.get_collection(self.collection, embedding_function=None)

        import torch
        from transformers import AutoModel, AutoTokenizer
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self._tok = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModel.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device).eval()

    def _encode(self, query: str):
        import torch
        from torch import nn
        self._ensure_dense()
        with torch.inference_mode():
            enc = self._tok([query], padding=True, truncation=True,
                            max_length=1024, return_tensors="pt").to(self.device)
            vec = self._model(**enc).last_hidden_state[:, 0]      # CLS
            vec = nn.functional.normalize(vec.float(), p=2, dim=1)[0]
        return vec.tolist()

    def dense_search(self, query: str, pool: int = 50) -> list[tuple[str, float]]:
        vec = self._encode(query)
        res = self._coll.query(query_embeddings=[vec], n_results=pool)
        return [(cid, 1 - dist) for cid, dist in
                zip(res["ids"][0], res["distances"][0], strict=True)]

    def sparse_search(self, query: str, pool: int = 50) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(self.chunk_ids[i], float(scores[i])) for i in order[:pool]]

    # ---------------------------------------------------------------- 融合
    def search(self, query: str, k: int = 5, mode: str = "hybrid",
               dense_pool: int = 50, sparse_pool: int = 50, rrf_k: int = 60,
               weights: tuple[float, float] = (1.0, 1.0)) -> list[dict]:
        """mode: dense | sparse | hybrid"""
        dense = self.dense_search(query, dense_pool) if mode in ("dense", "hybrid") else []
        sparse = self.sparse_search(query, sparse_pool) if mode in ("sparse", "hybrid") else []

        dense_score = dict(dense)
        if mode == "dense":
            ranked = [cid for cid, _ in dense]
            fused = {cid: 1.0 / (i + 1) for i, cid in enumerate(ranked)}
        elif mode == "sparse":
            ranked = [cid for cid, _ in sparse]
            fused = {cid: 1.0 / (i + 1) for i, cid in enumerate(ranked)}
        else:
            fused = rrf_fuse([[cid for cid, _ in dense], [cid for cid, _ in sparse]],
                             k=rrf_k, weights=list(weights))

        out = []
        for cid in sorted(fused, key=lambda c: fused[c], reverse=True)[:k]:
            c = self.chunks[cid]
            out.append({
                "chunk_id": cid,
                "doc_id": c["doc_id"],
                "url": c["url"],
                "title_path": c["title_path"],
                "section": c["section"],
                "text": c["text"],
                "rrf_score": fused[cid],
                "dense_sim": dense_score.get(cid),
            })
        return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--mode", default="hybrid", choices=["dense", "sparse", "hybrid"])
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for i, h in enumerate(HybridRetriever().search(a.query, a.k, a.mode), 1):
        print(f"[{i}] rrf={h['rrf_score']:.4f} dense={h['dense_sim']} {h['chunk_id']}")
        print(f"    {h['title_path']}\n    {h['url']}")
