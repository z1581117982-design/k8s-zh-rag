#!/usr/bin/env python3
"""P3 评测集构建：半自动出题。

为什么必须半自动：手写 80 题要 8 小时，纯 LLM 出题又不可信。折中是
**LLM 出题 + 人工抽检 20 条**，这也是面试被追问时唯一站得住的答案。

分级相关度的定义（这是 nDCG 有意义的前提）：
    2 = gold chunk（题目就是从它出的）
    1 = 同文档同 H2 的其他 chunk（相关但不完整）
    0 = 其他
如果每题只有 1 个 gold，nDCG@5 会退化成 MRR，指标等于白算。这里用同小节
chunk 自动标 1，是廉价但可解释的近似，报告里必须写明这个口径。

不可答题单列（level=unanswerable），用来算拒答准确率。它们不从语料出题，
而是问语料里根本不存在的东西。

用法：
  python bench/build_eval.py --n 70          # 生成 70 道可答题 + 10 道不可答
  python bench/build_eval.py --n 6 --dry     # 先小批量验格式
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

from keys import load_api_key                    # noqa: E402
from generate import call_llm                    # noqa: E402

# 分区配额：按 chunk 占比略作平衡，reference 全是标识符题，太多会偏科
SECTION_QUOTA = {"concepts": 25, "tasks": 15, "reference": 25, "tutorials": 5}

UNANSWERABLE = [
    "React 的 useEffect 在什么时机触发",
    "Python 的 GIL 对多线程有什么影响",
    "AWS EKS 的节点组按需计费是怎么算的",
    "Nginx 的 gzip 压缩怎么配置",
    "MySQL 的间隙锁在什么隔离级别下生效",
    "Kubernetes 商业支持的年费是多少",
    "如何用 Terraform 管理阿里云 VPC",
    "Docker Compose 的 depends_on 能保证启动顺序吗",
    "Redis 的缓存击穿怎么解决",
    "Git 的 rebase 和 merge 有什么区别",
]

GEN_PROMPT = """你是 Kubernetes 中文文档的使用者。请根据下面这段文档内容，提出一个
中文问题，要求：

1. 答案必须完全来自这段内容，不需要其他资料；
2. 问得像真实用户会问的话，不要照抄标题；
3. 不要提到「这段文档」「上述内容」之类，直接问问题本身；
4. 只输出问题这一行，不要解释，不要加引号。

【文档内容】
{text}
"""


def gen_question(chunk: dict, key: str) -> str | None:
    text = chunk["text"][:900]
    messages = [{"role": "user", "content": GEN_PROMPT.format(text=text)}]
    try:
        data = call_llm(messages, key, temperature=0.7, max_tokens=120)
        q = data["choices"][0]["message"]["content"].strip()
    except Exception as exc:                        # noqa: BLE001
        print(f"  [skip] {type(exc).__name__}: {exc}", file=sys.stderr)
        return None
    q = q.strip('"“”').strip()
    if not q or len(q) < 6 or len(q) > 90:
        return None
    return q


def pick_chunks(chunks: list[dict], n: int, rng: random.Random) -> list[dict]:
    """按分区配额抽样，同一文档只取一个 chunk，避免题目重复。

    配额要按 n 等比缩放：否则小批量时会先把第一个分区填满，题目全挤在一处。
    """
    by_section: dict[str, list[dict]] = {}
    for c in chunks:
        by_section.setdefault(c["section"], []).append(c)

    total_quota = sum(SECTION_QUOTA.values())
    scaled = {s: max(1, round(q / total_quota * n)) for s, q in SECTION_QUOTA.items()}

    picked: list[dict] = []
    seen_docs: set[str] = set()
    for section, quota in scaled.items():
        pool = [c for c in by_section.get(section, []) if c["n_chars"] >= 200]
        rng.shuffle(pool)
        taken = 0
        for c in pool:
            if taken >= quota:
                break
            if c["doc_id"] in seen_docs:
                continue
            seen_docs.add(c["doc_id"])
            picked.append(c)
            taken += 1

    # 配额取整可能不足，从剩余池子里补齐
    if len(picked) < n:
        rest = [c for c in chunks
                if c["n_chars"] >= 200 and c["doc_id"] not in seen_docs]
        rng.shuffle(rest)
        for c in rest:
            if len(picked) >= n:
                break
            if c["doc_id"] in seen_docs:
                continue
            seen_docs.add(c["doc_id"])
            picked.append(c)

    rng.shuffle(picked)
    return picked[:n]


def build_graded_rels(chunks: list[dict], gold: dict) -> list[dict]:
    """2 = gold；1 = 同文档同 H2 的其他 chunk；0 省略（不写进文件，节省体积）。"""
    rels = [{"chunk_id": gold["chunk_id"], "rel": 2}]
    for c in chunks:
        if c["chunk_id"] == gold["chunk_id"]:
            continue
        if c["doc_id"] == gold["doc_id"] and c["h2"] == gold["h2"]:
            rels.append({"chunk_id": c["chunk_id"], "rel": 1})
    return rels


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="data/02_chunks/chunks_v1.jsonl")
    ap.add_argument("--out", default="eval/queries_dev.jsonl")
    ap.add_argument("--n", type=int, default=70)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry", action="store_true", help="只跑 6 题验证格式")
    args = ap.parse_args()

    chunks = [json.loads(line) for line in open(args.chunks, encoding="utf-8")]
    rng = random.Random(args.seed)
    key = load_api_key()

    target = 6 if args.dry else args.n
    picked = pick_chunks(chunks, target, rng)
    print(f"抽样 {len(picked)} 个 chunk（分区："
          f"{ {s: sum(1 for c in picked if c['section'] == s) for s in SECTION_QUOTA} }）")

    records: list[dict] = []
    for i, c in enumerate(picked, 1):
        q = gen_question(c, key)
        if not q:
            continue
        records.append({
            "qid": f"q{len(records)+1:03d}",
            "query": q,
            "level": "single",
            "section": c["section"],
            "gold_chunk_id": c["chunk_id"],
            "gold_doc_id": c["doc_id"],
            "gold_url": c["url"],
            "graded_rels": build_graded_rels(chunks, c),
            "source": "llm",
            "reviewed": False,
            "verdict": None,          # 人工抽检时填: keep / drop / edit
        })
        print(f"  [{i}/{len(picked)}] {q[:60]}")

    for q in UNANSWERABLE[: (3 if args.dry else len(UNANSWERABLE))]:
        records.append({
            "qid": f"q{len(records)+1:03d}",
            "query": q,
            "level": "unanswerable",
            "section": "out_of_domain",
            "gold_chunk_id": None,
            "gold_doc_id": None,
            "gold_url": None,
            "graded_rels": [],
            "source": "manual",
            "reviewed": True,
            "verdict": "keep",
        })

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_ans = sum(1 for r in records if r["level"] == "single")
    n_unans = sum(1 for r in records if r["level"] == "unanswerable")
    print(f"\n写出 {len(records)} 题 -> {args.out}（可答 {n_ans} / 不可答 {n_unans}）")
    print("下一步：人工抽检 20 条，把 verdict 填成 keep/drop/edit，reviewed=true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
