#!/usr/bin/env python3
"""自测入口：交互式问答 + 检索明细。

为什么要打印 hits：
  测试时最常见的困惑是「答错了到底是检索的锅还是生成的锅」。
  判据只有一句话：**hits 里有正确的 chunk → 生成的问题；没有 → 检索的问题。**
  所以每次回答后都把 top-k 打出来，否则没法归因。

命令：
  python src/ask.py                      # 交互模式，输入问题回车
  python src/ask.py "Pod 驱逐的条件"      # 单次提问
  python src/ask.py --no-llm             # 只看检索，不花钱

交互模式下可用：
  :mode dense|sparse|hybrid   切换检索方式（对比三组消融的最快方式）
  :k 10                       改候选数
  :hits                       显示/隐藏检索明细
  :quit  或 空行              退出
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from keys import load_api_key, mask              # noqa: E402
from retrieve import HybridRetriever             # noqa: E402

BAR = "─" * 76


def show_hits(hits: list[dict]) -> None:
    print(f"\n{BAR}\n[检索] {len(hits)} 条候选")
    for i, h in enumerate(hits, 1):
        dense = "—" if h["dense_sim"] is None else f"{h['dense_sim']:.3f}"
        print(f"  {i:>2}. rrf={h['rrf_score']:.4f}  dense={dense:<6} "
              f"{h['chunk_id']}")
        print(f"      {h['title_path'][:70]}")
        print(f"      {h['text'][:90].replace(chr(10), ' ')}…")


def ask_once(query: str, retriever: HybridRetriever, k: int, mode: str,
             min_dense: float, use_llm: bool, show: bool) -> None:
    if not use_llm:
        hits = retriever.search(query, k=k, mode=mode)
        show_hits(hits)
        return

    from generate import answer as gen_answer
    out = gen_answer(query, retriever, k=k, mode=mode, min_dense=min_dense)

    if show:
        show_hits(out["hits"])

    print(f"\n{BAR}\n[回答]")
    print(out["answer"])

    if out["citations"]:
        print(f"\n{BAR}\n[引用]")
        for c in out["citations"]:
            print(f"  [{c['n']}] {c['title_path']}")
            print(f"      {c['url']}")

    usage = out.get("usage") or {}
    tail = f"refused={out['refused']}  reason={out['reason']}"
    if usage:
        tail += f"  tokens={usage.get('total_tokens', '?')}"
    print(f"\n[{tail}]")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="*", help="留空进入交互模式")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--mode", default="hybrid", choices=["dense", "sparse", "hybrid"])
    ap.add_argument("--min-dense", type=float, default=0.35)
    ap.add_argument("--no-llm", action="store_true", help="只检索，不调用模型")
    ap.add_argument("--no-hits", action="store_true", help="不打印检索明细")
    args = ap.parse_args()

    print("[BASELINE] 加载中（首次会读 bge-m3，约 10–40 秒）…")
    retriever = HybridRetriever()
    print(f"[BASELINE] chunks={len(retriever.chunks)}  "
          f"collection={retriever.collection}")
    if not args.no_llm:
        print(f"[BASELINE] api key = {mask(load_api_key(required=False))}")

    show = not args.no_hits
    k, mode = args.k, args.mode

    if args.query:
        ask_once(" ".join(args.query), retriever, k, mode,
                 args.min_dense, not args.no_llm, show)
        return 0

    print("\n输入问题，回车。空行退出。命令：:mode dense|sparse|hybrid · :k N · :hits · :quit")
    while True:
        try:
            line = input("\n[问题] ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            break
        if line in (":quit", ":q", "exit", "quit"):
            break
        if line == ":hits":
            show = not show
            print(f"[hits] {'开' if show else '关'}")
            continue
        if line.startswith(":mode"):
            parts = line.split()
            if len(parts) == 2 and parts[1] in ("dense", "sparse", "hybrid"):
                mode = parts[1]
                print(f"[mode] {mode}")
            else:
                print("[mode] 用法：:mode dense|sparse|hybrid")
            continue
        if line.startswith(":k"):
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                k = int(parts[1])
                print(f"[k] {k}")
            else:
                print("[k] 用法：:k 10")
            continue
        try:
            ask_once(line, retriever, k, mode, args.min_dense, not args.no_llm, show)
        except Exception as exc:                       # noqa: BLE001
            print(f"[错误] {type(exc).__name__}: {exc}")
            print("（错误原文保留，不要当成拒答）")
    print("[退出]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
