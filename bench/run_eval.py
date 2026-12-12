#!/usr/bin/env python3
"""P3 评测：检索侧指标 + 四组消融 + 拒答阈值校准。

一次 query 只编码一遍，dense / sparse / hybrid 从同一份候选派生，
所以前三组几乎不额外花时间。第四组 rerank 分阶段跑：
先跑完召回并释放 bge-m3，再加载 reranker —— 8G 显存上两个模型硬共存会 OOM。

指标口径（报告里必须写清楚，否则数字没有意义）：
  Recall@k   gold(rel=2) 落在前 k 的比例
  nDCG@10    分级相关度 2/1/0，增益 2^rel-1，折损 log2(i+1)
  MRR@10     第一个 rel=2 的排名倒数

拒答阈值 τ 的定法（关键，别搞反）：
  τ 只能由**负样本**决定：tau = quantile(负样本 top1 sigmoid, 0.95)。
  正样本只用来验收（TPR 是否 >= 0.9），绝不能用正样本分位数定 τ ——
  本评测集的题由 chunk 反生成、偏简单，正样本分数虚高，τ 会被抬到过拒答。
  负样本 = 10 条不可答题 + 70 条「可答题池内非 gold 的最高分」（难负例）。

用法：
  python bench/run_eval.py                     # 四组全跑
  python bench/run_eval.py --modes dense,sparse,hybrid   # 不跑 rerank（快）
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

from retrieve import HybridRetriever, rrf_fuse   # noqa: E402

DENSE_POOL = 50
SPARSE_POOL = 50
RRF_K = 60
RERANK_POOL = 40


def dcg(gains: list[int]) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at(ranking: list[str], rel_of: dict[str, int], k: int) -> float:
    gains = [rel_of.get(cid, 0) for cid in ranking[:k]]
    ideal = sorted(rel_of.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg > 0 else 0.0


def mrr_at(ranking: list[str], rel_of: dict[str, int], k: int) -> float:
    for i, cid in enumerate(ranking[:k], 1):
        if rel_of.get(cid, 0) >= 2:
            return 1.0 / i
    return 0.0


def recall_at(ranking: list[str], gold: str | None, k: int) -> float:
    if not gold:
        return 0.0
    return 1.0 if gold in ranking[:k] else 0.0


def quantile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(int(round(q * (len(s) - 1))), len(s) - 1)]


def bootstrap_ci(xs: list[float], q: float, iters: int = 1000,
                 alpha: float = 0.05) -> tuple[float, float]:
    if len(xs) < 2:
        return (0.0, 1.0)
    rng = random.Random(0)
    vals = []
    for _ in range(iters):
        vals.append(quantile([rng.choice(xs) for _ in range(len(xs))], q))
    vals.sort()
    return (vals[int(alpha / 2 * iters)], vals[int((1 - alpha / 2) * iters)])


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="eval/queries_dev.jsonl")
    ap.add_argument("--modes", default="dense,sparse,hybrid,hybrid_rerank")
    ap.add_argument("--k", default="5,20")
    ap.add_argument("--out", default="artifacts/baseline.json")
    ap.add_argument("--calib-out", default="artifacts/calibration.json")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    ks = [int(x) for x in args.k.split(",")]
    top_k = max(max(ks), 20)
    need_rerank = "hybrid_rerank" in modes

    rows = [json.loads(line) for line in open(args.queries, encoding="utf-8")]
    rows = [r for r in rows if r.get("verdict") != "drop"]
    if args.limit:
        rows = rows[: args.limit]
    answerable = [r for r in rows if r["level"] != "unanswerable"]
    if not answerable:
        print("[FAIL] 没有可评测的题目")
        return 2
    print(f"题目 {len(rows)}（可答 {len(answerable)} / 不可答 "
          f"{len(rows) - len(answerable)}），模型组 {modes}")

    retriever = HybridRetriever()
    per_mode = {m: {"recall": {k: [] for k in ks}, "ndcg": [], "mrr": []} for m in modes}
    pending: list[dict] = []
    misses: list[dict] = []

    for i, r in enumerate(rows, 1):
        dense_pairs = retriever.dense_search(r["query"], DENSE_POOL)
        sparse_pairs = retriever.sparse_search(r["query"], SPARSE_POOL)
        dense = [cid for cid, _ in dense_pairs]
        sparse = [cid for cid, _ in sparse_pairs]
        fused = sorted(rrf_fuse([dense, sparse], k=RRF_K).items(),
                       key=lambda kv: kv[1], reverse=True)
        hybrid = [cid for cid, _ in fused]
        rankings = {"dense": dense, "sparse": sparse, "hybrid": hybrid}

        rel_of = {x["chunk_id"]: x["rel"] for x in r.get("graded_rels", [])}
        gold = r.get("gold_chunk_id")
        # 不可答题没有 gold，算进检索指标会把均值按 0 拉低，只用于校准
        if r["level"] != "unanswerable":
            for m in modes:
                if m not in rankings:
                    continue
                rk = rankings[m][:top_k]
                for k in ks:
                    per_mode[m]["recall"][k].append(recall_at(rk, gold, k))
                per_mode[m]["ndcg"].append(ndcg_at(rk, rel_of, 10))
                per_mode[m]["mrr"].append(mrr_at(rk, rel_of, 10))

        if gold and gold not in hybrid[:top_k]:
            misses.append({"qid": r["qid"], "query": r["query"], "gold": gold})

        if need_rerank:
            pending.append({
                "qid": r["qid"], "query": r["query"], "level": r["level"],
                "gold": gold, "rel_of": rel_of,
                "pool": hybrid[:RERANK_POOL],
                # 稠密相似度也留一份：它可能是比 rerank 绝对分更好的拒答信号
                "dense_sim": {cid: s for cid, s in dense_pairs},
            })
        if i % 10 == 0:
            print(f"  {i}/{len(rows)}")

    # ---------------------------------------------------------- rerank 阶段
    calib: dict = {}
    if need_rerank:
        print("\n[rerank] 释放 bge-m3，加载 reranker…")
        retriever._model = None
        retriever._tok = None
        retriever._coll = None
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:                            # noqa: BLE001
            pass

        from rerank import Reranker
        rr = Reranker()

        pos_rerank: list[float] = []
        neg_rerank: list[float] = []
        pos_dense: list[float] = []
        neg_dense: list[float] = []

        for i, item in enumerate(pending, 1):
            hits = [{"chunk_id": cid, "text": retriever.chunks[cid]["text"]}
                    for cid in item["pool"] if cid in retriever.chunks]
            ranked, all_scores = rr.rank(item["query"], hits, top_n=len(hits))
            ranking = [h["chunk_id"] for h in ranked]

            rel_of, gold = item["rel_of"], item["gold"]
            rk = ranking[:top_k]
            if item["level"] != "unanswerable":
                for k in ks:
                    per_mode["hybrid_rerank"]["recall"][k].append(recall_at(rk, gold, k))
                per_mode["hybrid_rerank"]["ndcg"].append(ndcg_at(rk, rel_of, 10))
                per_mode["hybrid_rerank"]["mrr"].append(mrr_at(rk, rel_of, 10))

            top1_rr = ranked[0]["rerank_score"] if ranked else 0.0
            sim = item["dense_sim"]
            top1_dense = max((sim.get(cid, 0.0) for cid in item["pool"]), default=0.0)
            # 难负例只取 rel=0：池内 rel=1 的 chunk 是「相关但不完整」，值得高分，
            # 把它们当负例会把 τ 抬到荒谬的 0.998。
            neg_rr = [s for h, s in zip(ranked, all_scores, strict=True)
                      if rel_of.get(h["chunk_id"], 0) == 0]
            neg_de = [sim.get(cid, 0.0) for cid in item["pool"]
                      if rel_of.get(cid, 0) == 0]
            if item["level"] == "unanswerable":
                neg_rerank.append(top1_rr)
                neg_dense.append(top1_dense)
            else:
                pos_rerank.append(top1_rr)
                pos_dense.append(top1_dense)
                if neg_rr:
                    neg_rerank.append(max(neg_rr))
                if neg_de:
                    neg_dense.append(max(neg_de))
            if i % 10 == 0:
                print(f"  rerank {i}/{len(pending)}")

        def calibrate(pos: list[float], neg: list[float], name: str) -> dict:
            tau = quantile(neg, 0.95)
            lo, hi = bootstrap_ci(neg, 0.95)
            tpr = (sum(1 for s in pos if s >= tau) / len(pos)) if pos else 0.0
            return {
                "signal": name,
                "tau": round(tau, 4),
                "tau_ci95": [round(lo, 4), round(hi, 4)],
                "n_pos": len(pos), "n_neg": len(neg),
                "tpr_at_tau": round(tpr, 4),
                "pos_median": round(quantile(pos, 0.5), 4),
                "neg_median": round(quantile(neg, 0.5), 4),
            }

        c_rr = calibrate(pos_rerank, neg_rerank, "rerank_top1_sigmoid")
        c_de = calibrate(pos_dense, neg_dense, "dense_top1_cosine")
        # 在同样 5% 误拒预算下，谁的 TPR 高就用谁当硬闸
        primary = c_rr if c_rr["tpr_at_tau"] >= c_de["tpr_at_tau"] else c_de
        calib = {
            "primary": primary["signal"],
            "primary_tau": primary["tau"],
            "primary_tpr": primary["tpr_at_tau"],
            "signals": {"rerank": c_rr, "dense": c_de},
            "n_negatives": len(neg_rerank),
            "sample_warning": ("负样本 < 100，95 分位分辨率不足；建议补到 110-130 条"
                               if len(neg_rerank) < 100 else None),
        }

    # ---------------------------------------------------------- 汇总
    def avg(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    print("\n" + "=" * 70)
    print(f"{'mode':<16}" + "".join(f"{'R@' + str(k):>9}" for k in ks) +
          f"{'nDCG@10':>10}{'MRR@10':>9}")
    print("-" * 70)
    summary = {}
    for m in modes:
        d = per_mode[m]
        if not d["ndcg"]:
            continue
        summary[m] = {
            **{f"recall@{k}": round(avg(d["recall"][k]), 4) for k in ks},
            "ndcg@10": round(avg(d["ndcg"]), 4),
            "mrr@10": round(avg(d["mrr"]), 4),
            "n": len(d["ndcg"]),
        }
        print(f"{m:<16}" + "".join(f"{avg(d['recall'][k]):>9.4f}" for k in ks) +
              f"{avg(d['ndcg']):>10.4f}{avg(d['mrr']):>9.4f}")

    if calib:
        print("\n拒答信号对比（同为负样本 95 分位，看谁在 5% 误拒下保留更多可答题）")
        print(f"{'signal':<24}{'tau':>8}{'95%CI':>18}{'TPR':>8}"
              f"{'pos中位':>9}{'neg中位':>9}")
        for key in ("rerank", "dense"):
            s = calib["signals"][key]
            ci = f"[{s['tau_ci95'][0]:.3f},{s['tau_ci95'][1]:.3f}]"
            mark = " <-" if s["signal"] == calib["primary"] else ""
            print(f"{s['signal']:<24}{s['tau']:>8.4f}{ci:>18}"
                  f"{s['tpr_at_tau']:>8.3f}{s['pos_median']:>9.3f}"
                  f"{s['neg_median']:>9.3f}{mark}")
        print(f"选定硬闸：{calib['primary']}  τ={calib['primary_tau']}  "
              f"TPR={calib['primary_tpr']}（验收线 0.90）")
        if calib["sample_warning"]:
            print(f"  [warn] {calib['sample_warning']}")

    print(f"\n未召回（hybrid）: {len(misses)}")
    for m in misses[:5]:
        print(f"  {m['qid']} {m['query'][:50]} -> {m['gold']}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "calibration": calib, "misses": misses},
                  fh, ensure_ascii=False, indent=2)
    if calib:
        with open(args.calib_out, "w", encoding="utf-8") as fh:
            json.dump(calib, fh, ensure_ascii=False, indent=2)
    print(f"\n写出 {args.out}" + (f" 和 {args.calib_out}" if calib else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
