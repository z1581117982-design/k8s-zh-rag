#!/usr/bin/env python3
"""索引导通性冒烟测试：编码一条 query，查 Chroma，打印候选。

这不是评测，只回答一个问题：索引建对了没有。
真正的评测在 bench/run_eval.py（P3），要跑 Recall@k 和 nDCG。

用法：
  python bench/smoke_query.py "Pod 驱逐的触发条件有哪些" "kubectl drain 参数"
"""
from __future__ import annotations

import os
import sys

import chromadb
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "BAAI/bge-m3"
DB = "data/03_index/chroma_v1"
COLLECTION = "docs_v1"
TOP_K = 5


def main() -> int:
    queries = sys.argv[1:] or ["Pod 驱逐的触发条件有哪些"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()

    client = chromadb.PersistentClient(path=DB)
    coll = client.get_collection(COLLECTION, embedding_function=None)
    print(f"collection={COLLECTION} count={coll.count()}\n")

    with torch.inference_mode():
        for q in queries:
            enc = tok([q], padding=True, truncation=True, max_length=1024,
                      return_tensors="pt").to(device)
            vec = model(**enc).last_hidden_state[:, 0]           # CLS pooling
            vec = nn.functional.normalize(vec.float(), p=2, dim=1)[0].tolist()

            res = coll.query(query_embeddings=[vec], n_results=TOP_K)
            print("=" * 78)
            print(f"Q: {q}")
            for i, (cid, dist, meta, doc) in enumerate(zip(
                res["ids"][0], res["distances"][0],
                res["metadatas"][0], res["documents"][0], strict=True
            )):
                score = 1 - dist          # cosine 距离 -> 相似度
                print(f"\n  [{i+1}] {score:.4f}  {cid}  ({meta['section']})")
                print(f"      {meta['title_path']}")
                print(f"      {meta['url']}")
                print(f"      {doc[:110].replace(chr(10), ' ')}")
            print()
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
