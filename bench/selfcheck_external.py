#!/usr/bin/env python3
"""自检索 sanity check：用正例原文当 query，看能不能召回它自己。

这是整套评测里唯一能证明「代码没写错」的实验：
如果连 query=文档本身都召回不到自己，那 Recall 的数字再漂亮也是假的。
预期 Recall@1 = 1.0（允许极少数因文本重复导致的顶替）。

复用 eval_external.py 已经建好的向量矩阵，不重复编码语料。

用法：
  python bench/selfcheck_external.py
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

EMB_DIM = 1024


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/external/t2")
    ap.add_argument("--emb", default="data/external/t2/pool25k_emb.npy")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--pool-size", type=int, default=25000)
    ap.add_argument("--out", default="artifacts/selfcheck_t2.json")
    args = ap.parse_args()

    corpus = pq.read_table(f"{args.base}/corpus.parquet").to_pylist()
    queries = pq.read_table(f"{args.base}/queries.parquet").to_pylist()
    qrels = pq.read_table(f"{args.base}/qrels.parquet").to_pylist()

    gold: dict[str, set[str]] = {}
    for r in qrels:
        if r["score"] > 0:
            gold.setdefault(str(r["qid"]), set()).add(str(r["pid"]))

    pids = [str(r["_id"]) for r in corpus]
    texts = [r["text"] for r in corpus]

    # 复现 eval_external 的同一个 pool，保证矩阵与 pid 顺序一致
    rng = random.Random(args.seed)
    qpool = [str(q["_id"]) for q in queries if str(q["_id"]) in gold]
    picked = rng.sample(qpool, 300)
    if args.pool_size and args.pool_size < len(corpus):
        need = {p for q in picked for p in gold[q]}
        rest = [pid for pid in pids if pid not in need]
        rng.shuffle(rest)
        keep = need | set(rest[: max(0, args.pool_size - len(need))])
        idx = [i for i, pid in enumerate(pids) if pid in keep]
        pids = [pids[i] for i in idx]
        texts = [texts[i] for i in idx]

    matrix = np.ascontiguousarray(np.load(args.emb, mmap_mode="r"), dtype=np.float32)
    assert matrix.shape[0] == len(pids), f"{matrix.shape[0]} != {len(pids)}"
    print(f"pool {len(pids):,} 篇，矩阵 {matrix.shape}")

    # 取 n 个有正例的 passage 当 query
    pset = set(pids)                      # 必须在推导式外构造，否则变成 O(n²)
    pos_pids = [p for s in gold.values() for p in s if p in pset]
    rng2 = random.Random(args.seed)
    sample = rng2.sample(pos_pids, min(args.n, len(pos_pids)))
    idx_of = {p: i for i, p in enumerate(pids)}

    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(
        args.model, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()

    hits_at1 = 0
    hits_at10 = 0
    rows = []
    with torch.inference_mode():
        for pid in sample:
            i = idx_of[pid]
            enc = tok([texts[i]], padding=True, truncation=True,
                      max_length=256, return_tensors="pt").to(device)
            v = model(**enc).last_hidden_state[:, 0]
            v = nn.functional.normalize(v.float(), p=2, dim=1)[0].cpu().numpy()
            sims = matrix @ v.astype(np.float32)
            top = np.argsort(-sims)[:10]
            top_pids = [pids[j] for j in top]
            rank = top_pids.index(pid) + 1 if pid in top_pids else None
            hits_at1 += 1 if rank == 1 else 0
            hits_at10 += 1 if rank and rank <= 10 else 0
            rows.append({"pid": pid, "rank": rank, "top1_sim": float(sims[top[0]])})

    n = len(sample)
    print(f"\n自检索 {n} 条")
    print(f"  Recall@1  = {hits_at1}/{n} = {hits_at1/n:.4f}")
    print(f"  Recall@10 = {hits_at10}/{n} = {hits_at10/n:.4f}")
    bad = [r for r in rows if r["rank"] != 1]
    for r in bad[:5]:
        print(f"  miss: pid={r['pid']} rank={r['rank']} top1_sim={r['top1_sim']:.4f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"n": n, "recall@1": hits_at1 / n, "recall@10": hits_at10 / n,
                   "misses": bad}, fh, ensure_ascii=False, indent=2)
    print(f"\n写出 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
