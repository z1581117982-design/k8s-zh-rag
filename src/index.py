#!/usr/bin/env python3
"""P1.5 建索引：chunks -> 向量 -> Chroma。

两段式设计（这不是过度工程，是 40 小时预算下的必需品）：
  Phase A  编码：chunks_v1.jsonl -> emb_parts/part-XXXX.parquet
  Phase B  入库：emb_parts/*.parquet -> Chroma 持久化目录

为什么拆开：GPU 编码和 sqlite 写入的速度差一个数量级，混在一起跑时任何一次
崩溃都要从头重来。拆开后 Phase A 按 part 落盘、可断点续跑，Phase B 可以独立重做。

三个容易踩错的地方（都是照规格定的，别随手改）：
  1. bge-m3 用 **CLS pooling**，不是 mean pooling。用错会让整条链路掉点，
     而且不会报错，只是召回悄悄变差。
  2. 建 collection 时必须显式 embedding_function=None。否则 Chroma 会用默认的
     MiniLM 把 8901 条重新编一遍，白烧十几分钟还可能串味。
  3. 向量先落 parquet 再灌库；add() 必须显式传 embeddings。

用法：
  python src/index.py --bench 200          # 只测吞吐，不写库（先跑这个）
  python src/index.py                      # 全量：编码 + 入库
  python src/index.py --phase a|b          # 只跑其中一段
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn

MODEL_ID = "BAAI/bge-m3"
EMB_DIM = 1024
COLLECTION = "docs_v1"


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- Phase A
def load_model(model_id: str, device: str, fp16: bool):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.float16 if (fp16 and device == "cuda") else torch.float32
    model = AutoModel.from_pretrained(model_id, torch_dtype=dtype)
    model.to(device).eval()
    return tok, model


@torch.inference_mode()
def encode(texts: list[str], tok, model, device: str, max_length: int, batch: int) -> np.ndarray:
    """CLS pooling + L2 归一化。bge-m3 用 CLS，不是 mean。"""
    feats = []
    for i in range(0, len(texts), batch):
        chunk = texts[i: i + batch]
        enc = tok(chunk, padding=True, truncation=True,
                  max_length=max_length, return_tensors="pt").to(device)
        out = model(**enc).last_hidden_state[:, 0]          # CLS
        out = nn.functional.normalize(out.float(), p=2, dim=1)
        feats.append(out.cpu().numpy().astype("float32"))
    return np.vstack(feats) if feats else np.zeros((0, EMB_DIM), dtype="float32")


def read_chunks(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def token_stats(tok, texts: list[str], max_length: int) -> None:
    lens = [len(tok(t, truncation=False)["input_ids"]) for t in texts[:2000]]
    if not lens:
        return
    arr = np.array(lens)
    over = int((arr > max_length).sum())
    log(f"  token 长度  p50={int(np.percentile(arr, 50))} "
        f"p95={int(np.percentile(arr, 95))} p99={int(np.percentile(arr, 99))} "
        f"max={int(arr.max())} | 超长(>{max_length}) {over}/{len(arr)}")


def phase_a(args) -> list[str]:
    chunks = read_chunks(args.chunks)
    if args.limit:
        chunks = chunks[: args.limit]
    log(f"[A] chunks={len(chunks)}  model={args.model}  device={args.device}")

    tok, model = load_model(args.model, args.device, not args.no_fp16)
    token_stats(tok, [c["embed_text"] for c in chunks], args.max_length)

    # 按长度分桶，减少 padding 浪费
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]["embed_text"]))
    chunks = [chunks[i] for i in order]

    os.makedirs(args.emb_dir, exist_ok=True)
    part_size = args.part_size
    written: list[str] = []
    t0 = time.time()
    done = 0

    for p, start in enumerate(range(0, len(chunks), part_size)):
        part_path = os.path.join(args.emb_dir, f"part-{p:04d}.parquet")
        block = chunks[start: start + part_size]
        if os.path.exists(part_path):
            written.append(part_path)
            done += len(block)
            log(f"  part {p:04d} 已存在，跳过")
            continue
        vecs = encode([c["embed_text"] for c in block], tok, model,
                      args.device, args.max_length, args.batch)
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.table({
            "chunk_id": [c["chunk_id"] for c in block],
            "vector": pa.array([v.tolist() for v in vecs],
                               type=pa.list_(pa.float32(), EMB_DIM)),
        })
        pq.write_table(table, part_path)
        written.append(part_path)
        done += len(block)
        rate = done / max(time.time() - t0, 1e-6)
        eta = (len(chunks) - done) / rate if rate else 0
        log(f"  part {p:04d}  {done}/{len(chunks)}  "
            f"{rate:.1f} chunk/s  ETA {eta/60:.1f} min")

    elapsed = time.time() - t0
    if args.bench:
        log(f"[A] 吞吐 {len(chunks)/max(elapsed,1e-6):.1f} chunk/s  "
            f"用时 {elapsed:.1f}s")
        full_eta = 8901 / (len(chunks) / max(elapsed, 1e-6)) / 60
        log(f"[A] 外推全量 8901 条约 {full_eta:.1f} min（无断点续跑理想值）")
    return written


# ---------------------------------------------------------------- Phase B
def phase_b(args, parts: list[str]) -> None:
    import chromadb
    import pyarrow.parquet as pq

    chunks = {c["chunk_id"]: c for c in read_chunks(args.chunks)}
    os.makedirs(args.index_dir, exist_ok=True)
    client = chromadb.PersistentClient(path=args.index_dir)

    # 显式 embedding_function=None，否则 Chroma 会用默认模型把语料重编一遍
    coll = client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=None,
        metadata={
            "hnsw:space": "cosine",
            "hnsw:M": 16,
            "hnsw:construction_ef": 200,
            "hnsw:search_ef": 100,
        },
    )

    existing: set[str] = set()
    if coll.count():
        existing = set(coll.get(include=[])["ids"])
        log(f"[B] 库中已有 {len(existing)} 条，续跑")

    pending: list[tuple[str, list[float]]] = []
    for part in parts:
        tbl = pq.read_table(part)
        for cid, vec in zip(tbl["chunk_id"].to_pylist(), tbl["vector"].to_pylist()):
            if cid not in existing:
                pending.append((cid, vec))
    log(f"[B] 待写入 {len(pending)} 条")

    for start in range(0, len(pending), args.add_batch):
        block = pending[start: start + args.add_batch]
        ids = [c for c, _ in block]
        metas = []
        for cid in ids:
            c = chunks[cid]
            metas.append({
                "doc_id": c["doc_id"],
                "section": c["section"],
                "h2": c.get("h2") or "",
                "h3": c.get("h3") or "",
                "title_path": c["title_path"],
                "url": c["url"],
                "has_code": bool(c.get("has_code", False)),
                "n_chars": int(c.get("n_chars", 0)),
            })
        coll.add(
            ids=ids,
            embeddings=[v for _, v in block],
            documents=[chunks[c]["text"] for c in ids],
            metadatas=metas,
        )
        log(f"  写入 {min(start + args.add_batch, len(pending))}/{len(pending)}")

    log(f"[B] 完成，collection={COLLECTION} count={coll.count()}")


def main() -> int:
    ap = argparse.ArgumentParser(description="P1.5 建索引")
    ap.add_argument("--chunks", default="data/02_chunks/chunks_v1.jsonl")
    ap.add_argument("--emb-dir", default="data/02_chunks/emb_parts")
    ap.add_argument("--index-dir", default="data/03_index/chroma_v1")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--part-size", type=int, default=1000)
    ap.add_argument("--add-batch", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条，用于烟雾测试")
    ap.add_argument("--bench", action="store_true", help="只测吞吐，不写库")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--phase", choices=["a", "b", "all"], default="all")
    args = ap.parse_args()

    if not os.path.exists(args.chunks):
        log(f"[FAIL] 找不到 {args.chunks}")
        return 2

    parts: list[str] = []
    if args.phase in ("a", "all"):
        parts = phase_a(args)
    if args.bench:
        return 0
    if args.phase in ("b", "all"):
        if not parts:
            parts = sorted(
                os.path.join(args.emb_dir, f)
                for f in os.listdir(args.emb_dir)
                if f.endswith(".parquet")
            ) if os.path.isdir(args.emb_dir) else []
        if not parts:
            log("[FAIL] 没有可用的 embedding part")
            return 2
        phase_b(args, parts)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
