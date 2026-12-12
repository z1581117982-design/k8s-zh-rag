#!/usr/bin/env python3
"""人工抽检工具：一次一道题，看题干 + 出题依据的原文，按一个键定结论。

为什么不让手改 JSONL：
  80 条记录里手填 reviewed/verdict，改错一个字段整份评测集就废了，
  而且中途退出就前功尽弃。这个工具每次判定后立刻写盘，随时可以 Ctrl+C。

看什么（就三件事）：
  1. 题干别人看得懂吗        —— 「上述问题」这种指代不清的，drop
  2. 下面那段原文答得出吗    —— 原文里没这内容的，drop
  3. 答案唯一且对吗          —— 问「有哪些」却列举不全的，edit

按键：
  k = keep   题目合格，直接用
  d = drop   题干歧义 / 原文答不出 / 改起来比重写还费劲
  e = edit   方向对但有小毛病（错别字、指代不清、答案多写少写一条）
  s = 跳过（不计入，后面还会再问）
  q = 退出（已判定的都已保存）

用法：
  python bench/review.py                 # 随机抽 20 条
  python bench/review.py --sample 20     # 同上
  python bench/review.py --all           # 全部 80 条
  python bench/review.py --reset         # 清空之前的抽检结果重来
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime

BAR = "─" * 78
KEYS = {"k": "keep", "d": "drop", "e": "edit"}


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def save(path: str, rows: list[dict]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def chunk_text(rows: list[dict], path: str) -> dict[str, str]:
    """从 chunks 文件取 gold chunk 的正文，用来判断「这段能不能答出这题」。"""
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            c = json.loads(line)
            out[c["chunk_id"]] = c["text"]
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="eval/queries_dev.jsonl")
    ap.add_argument("--chunks", default="data/02_chunks/chunks_v1.jsonl")
    ap.add_argument("--sample", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--width", type=int, default=700, help="原文显示多少字")
    args = ap.parse_args()

    rows = load(args.queries)
    chunks = chunk_text(rows, args.chunks)

    if args.reset:
        for r in rows:
            r["reviewed"] = False
            r["verdict"] = None
            r["review_note"] = None
        save(args.queries, rows)
        print("已清空抽检结果")

    if args.all:
        picked = list(range(len(rows)))
    else:
        rng = random.Random(args.seed)
        picked = sorted(rng.sample(range(len(rows)), min(args.sample, len(rows))))

    todo = [i for i in picked if not rows[i].get("reviewed")]
    print(f"抽检范围 {len(picked)} 条，其中待判定 {len(todo)} 条")
    if not todo:
        print("都判完了。想重来加 --reset")
        return 0
    print("按键：k=keep  d=drop  e=edit  s=跳过  q=退出\n")

    done = 0
    for pos, idx in enumerate(picked, 1):
        r = rows[idx]
        if r.get("reviewed"):
            continue
        body = chunks.get(r.get("gold_chunk_id") or "", "")
        body = body[: args.width]

        print(BAR)
        print(f"[{pos}/{len(picked)}]  {r['qid']}   分区={r['section']}")
        print(f"\n题目：{r['query']}\n")
        if r["level"] == "unanswerable":
            print("（这道是刻意设计的「语料里没有答案」题，用来测拒答，"
                  "判断它确实不属于 Kubernetes 文档即可）")
        else:
            print(f"出题依据（这段原文应该能答出上面这题）：\n{body}\n")
            print(f"来源：{r.get('gold_url') or '—'}")
        print()

        while True:
            ans = input("结论 [k/d/e/s/q] （回车=keep）：").strip().lower()
            if ans in ("", "k"):
                verdict = "keep"
                break
            if ans in KEYS:
                verdict = KEYS[ans]
                break
            if ans == "s":
                verdict = None
                break
            if ans == "q":
                print("\n已保存，退出。")
                return 0
            print("  只认 k / d / e / s / q")

        if verdict is None:
            continue

        note = input("一句理由（可留空）：").strip()
        rows[idx]["verdict"] = verdict
        rows[idx]["review_note"] = note
        rows[idx]["reviewed"] = True
        rows[idx]["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
        save(args.queries, rows)
        done += 1

    total = sum(1 for r in rows if r.get("reviewed"))
    kept = sum(1 for r in rows if r.get("verdict") == "keep")
    dropped = sum(1 for r in rows if r.get("verdict") == "drop")
    edited = sum(1 for r in rows if r.get("verdict") == "edit")
    print(BAR)
    print(f"本次判定 {done} 条 | 累计已判 {total}/{len(rows)}")
    print(f"keep {kept} | edit {edited} | drop {dropped}")
    print(f"已写回 {args.queries}")
    print("下一步：python bench/run_eval.py  （drop 的会被自动跳过）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
