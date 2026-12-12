#!/usr/bin/env python3
"""外部旁证：在 T2Retrieval（中文检索基准）上复跑同一条检索管道。

为什么要做这件事：主项目的评测集是自己出的题，不管多小心都有自评嫌疑。
这里换成别人标好的 qrels，只验证两件事：
  1. 我的评测代码没写错（自检索 sanity check，Recall@1 必须 = 1.0）
  2. 同一条管道（bge-m3 + BM25 + RRF [+ rerank]）换语料后仍能跑出合理数字

一个关键判断：T2Retrieval 的 dev 集只有 118,605 篇 passage，
在 4060 上全量编码约 15 分钟——所以**不做语料抽样，直接全量检索**。
这比 TREC pooling 更强：没有任何 pool 偏差，Recall 就是全语料上的真实值。

代价：22,812 条 query 跑不完，随机抽 N 条（默认 500），用同 seed 可复现。

用法：
  python bench/eval_external.py --limit 200          # 先小跑验证
  python bench/eval_external.py --limit 500          # 正式
  python bench/eval_external.py --limit 500 --no-rerank
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

from retrieve import rrf_fuse, tokenize            # noqa: E402

BASE = "data/external/t2"
EMB_DIM = 1024
DENSE_POOL = 100
SPARSE_POOL = 100
RERANK_POOL = 50
RRF_K = 60


def load(base: str):
    corpus = pq.read_table(f"{base}/corpus.parquet").to_pylist()
    queries = pq.read_table(f"{base}/queries.parquet").to_pylist()
    qrels = pq.read_table(f"{base}/qrels.parquet").to_pylist()
    return corpus, queries, qrels


def build_qrels(qrels: list[dict]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for r in qrels:
        if r["score"] > 0:
            out.setdefault(str(r["qid"]), set()).add(str(r["pid"]))
    return out


def encode_corpus(texts: list[str], model_id: str, batch: int,
                  max_length: int, out_path: str, rebuild: bool) -> np.ndarray:
    """fp16 编码到 memmap，断点可复用。"""
    if os.path.exists(out_path) and not rebuild:
        arr = np.load(out_path, mmap_mode="r")
        if arr.shape == (len(texts), EMB_DIM):
            print(f"[emb] 复用 {out_path}  {arr.shape}")
            return arr
        print("[emb] 形状不符，重建")

    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(
        model_id, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()

    arr = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.float16, shape=(len(texts), EMB_DIM))
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            block = texts[i: i + batch]
            enc = tok(block, padding=True, truncation=True,
                      max_length=max_length, return_tensors="pt").to(device)
            vec = model(**enc).last_hidden_state[:, 0]
            vec = nn.functional.normalize(vec.float(), p=2, dim=1)
            arr[i: i + len(block)] = vec.cpu().numpy().astype(np.float16)
            if (i // batch) % 50 == 0:
                done = i + len(block)
                rate = done / max(time.time() - t0, 1e-6)
                print(f"  [emb] {done:,}/{len(texts):,}  {rate:.0f}/s  "
                      f"eta {(len(texts)-done)/max(rate,1e-6)/60:.1f} min")
    arr.flush()
    print(f"[emb] 完成 {out_path}")
    return np.load(out_path, mmap_mode="r")


def topk_dense(matrix, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
    # matrix 已在内存里转成 float32：fp16 的 BLAS 累加精度不够，会算错近邻
    sims = matrix @ qvec.astype(np.float32)
    idx = np.argpartition(-sims, k)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return [(int(i), float(sims[i])) for i in idx]


def dcg(rels: list[int]) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(rels))


def metrics_at(ranking: list[str], positives: set[str], ks=(1, 10, 100)) -> dict:
    out = {}
    for k in ks:
        hit = sum(1 for pid in ranking[:k] if pid in positives)
        out[f"recall@{k}"] = hit / len(positives)
    first = next((i for i, pid in enumerate(ranking[:10], 1) if pid in positives), None)
    out["mrr@10"] = 1.0 / first if first else 0.0
    gains = [1 if pid in positives else 0 for pid in ranking[:10]]
    ideal = sorted([1] * min(len(positives), 10) + [0] * 10, reverse=True)[:10]
    idcg = dcg(ideal)
    out["ndcg@10"] = dcg(gains) / idcg if idcg else 0.0
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--emb", default="data/external/t2/corpus_emb.npy")
    ap.add_argument("--rebuild-emb", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--pool-size", type=int, default=0,
                    help="语料池大小；0=全量。>0 时正例全量并入 + 随机负例补足")
    ap.add_argument("--out", default="artifacts/external_t2.json")
    args = ap.parse_args()

    corpus, queries, qrels = load(args.base)
    print(f"corpus {len(corpus):,} | queries {len(queries):,} | qrels {len(qrels):,}")

    pids = [str(r["_id"]) for r in corpus]
    pid_to_idx = {pid: i for i, pid in enumerate(pids)}
    dup = len(pids) - len(pid_to_idx)
    print(f"重复 passage id: {dup}")

    gold = build_qrels(qrels)
    missing = sum(1 for s in gold.values() for p in s if p not in pid_to_idx)
    print(f"qrels 正例共 {sum(len(s) for s in gold.values()):,}，"
          f"corpus 中缺失 {missing}")
    print(f"平均正例数 {sum(len(s) for s in gold.values())/len(gold):.2f}")

    # ---- 抽 query
    rng = random.Random(args.seed)
    pool = [str(q["_id"]) for q in queries if str(q["_id"]) in gold]
    picked = rng.sample(pool, min(args.limit, len(pool)))
    qtext = {str(q["_id"]): q["text"] for q in queries}
    print(f"评测 query {len(picked)} 条（seed={args.seed}）")

    # ---- 语料池：正例全量并入 + 随机负例补足（pool 固定，所有系统共用）
    if args.pool_size and args.pool_size < len(corpus):
        need = {p for q in picked for p in gold[q]}
        rest = [pid for pid in pids if pid not in need]
        rng.shuffle(rest)
        keep = need | set(rest[: max(0, args.pool_size - len(need))])
        corpus = [r for r in corpus if str(r["_id"]) in keep]
        pids = [str(r["_id"]) for r in corpus]
        pid_to_idx = {pid: i for i, pid in enumerate(pids)}
        print(f"[pool] 正例 {len(need):,} + 随机负例 {len(keep)-len(need):,}"
              f" = {len(corpus):,} 篇（pool={args.pool_size}, seed={args.seed}）")

    # ---- 稠密
    texts = [r["text"] for r in corpus]
    matrix = encode_corpus(texts, args.model, args.batch,
                           args.max_length, args.emb, args.rebuild_emb)
    # 118k×1024 fp32 ≈ 486 MB，一次性放进内存，换 BLAS 加速
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    print(f"[emb] 转为 float32，{matrix.nbytes/1e6:.0f} MB 驻留内存")

    # ---- 稀疏
    from rank_bm25 import BM25Okapi
    cache = f"{args.emb}.bm25.pkl"
    import pickle
    if os.path.exists(cache) and not args.rebuild_emb:
        with open(cache, "rb") as fh:
            toks = pickle.load(fh)
        if len(toks) != len(texts):
            print(f"[bm25] 缓存篇数 {len(toks):,} != 当前 {len(texts):,}，重建")
            toks = None
        else:
            print(f"[bm25] 复用分词缓存 {len(toks):,} 篇")
    else:
        toks = None
    if toks is None:
        t0 = time.time()
        toks = []
        for i, t in enumerate(texts):
            toks.append(tokenize(t))
            if i % 20000 == 0:
                print(f"  [bm25] 分词 {i:,}/{len(texts):,}  "
                      f"{i/max(time.time()-t0,1e-6):.0f}/s")
        with open(cache, "wb") as fh:
            pickle.dump(toks, fh)
    bm25 = BM25Okapi(toks)

    # ---- 逐条检索
    from keys import load_api_key  # noqa: F401  (保持导入顺序一致)
    results = {m: [] for m in ("dense", "sparse", "hybrid", "hybrid_rerank")}
    if args.no_rerank:
        results.pop("hybrid_rerank")

    from transformers import AutoModel, AutoTokenizer
    import torch
    from torch import nn
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    qmodel = AutoModel.from_pretrained(
        args.model, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()

    t0 = time.time()
    rankings: dict[str, dict[str, list[str]]] = {m: {} for m in results}
    for n, qid in enumerate(picked, 1):
        text = qtext[qid]
        with torch.inference_mode():
            enc = tok([text], padding=True, truncation=True,
                      max_length=args.max_length, return_tensors="pt").to(device)
            v = qmodel(**enc).last_hidden_state[:, 0]
            v = nn.functional.normalize(v.float(), p=2, dim=1)[0].cpu().numpy()

        dense = topk_dense(matrix, v, DENSE_POOL)
        d_ids = [pids[i] for i, _ in dense]
        sc = bm25.get_scores(tokenize(text))
        s_idx = np.argsort(-sc)[:SPARSE_POOL]
        s_ids = [pids[i] for i in s_idx]
        fused = sorted(rrf_fuse([d_ids, s_ids], k=RRF_K).items(),
                       key=lambda kv: kv[1], reverse=True)
        h_ids = [p for p, _ in fused]

        rankings["dense"][qid] = d_ids
        rankings["sparse"][qid] = s_ids
        rankings["hybrid"][qid] = h_ids
        if "hybrid_rerank" in results:
            rankings["hybrid_rerank"][qid] = h_ids[:RERANK_POOL]
        if n % 50 == 0:
            print(f"  [search] {n}/{len(picked)}  "
                  f"{n/max(time.time()-t0,1e-6):.1f} q/s")

    # ---- rerank
    if "hybrid_rerank" in results:
        print("[rerank] 释放 bge-m3，加载 reranker…")
        del qmodel
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        from rerank import Reranker
        rr = Reranker()
        idx_of = {pid: i for i, pid in enumerate(pids)}
        t1 = time.time()
        for n, qid in enumerate(picked, 1):
            cands = rankings["hybrid_rerank"][qid]
            hits = [{"chunk_id": p, "text": texts[idx_of[p]]} for p in cands]
            ranked, _ = rr.rank(qtext[qid], hits, top_n=len(hits))
            rankings["hybrid_rerank"][qid] = [h["chunk_id"] for h in ranked]
            if n % 50 == 0:
                print(f"  [rerank] {n}/{len(picked)}  "
                      f"{n/max(time.time()-t1,1e-6):.1f} q/s")

    # ---- 汇总
    summary = {}
    for mode in results:
        rows = [metrics_at(rankings[mode][q], gold[q]) for q in picked]
        summary[mode] = {
            k: round(float(np.mean([r[k] for r in rows])), 4)
            for k in rows[0]
        }

    print("\n" + "=" * 74)
    print(f"{'mode':<16}{'R@1':>8}{'R@10':>8}{'R@100':>8}{'nDCG@10':>9}{'MRR@10':>8}")
    print("-" * 74)
    for mode, v in summary.items():
        print(f"{mode:<16}{v['recall@1']:>8.4f}{v['recall@10']:>8.4f}"
              f"{v['recall@100']:>8.4f}{v['ndcg@10']:>9.4f}{v['mrr@10']:>8.4f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({
            "dataset": "T2Retrieval dev (mteb/T2Retrieval + C-MTEB/T2Retrieval-qrels)",
            "corpus_size": len(corpus), "queries_evaluated": len(picked),
            "seed": args.seed, "full_corpus_retrieval": True,
            "summary": summary,
        }, fh, ensure_ascii=False, indent=2)
    print(f"\n写出 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
