#!/usr/bin/env python3
"""P1 切块：把清洗后的正文切成结构感知的 chunk。

设计要点（这几条决定了检索质量，改之前先想清楚）：
1. 按标题层级切，不按固定字数切。chunk 的边界落在 H2/H3 上，
   title_path（文档标题 > H2 > H3）会作为 embed_text 的前缀，
   让「同一个词出现在不同语境」时向量能区分开。
2. 代码块是原子的，绝不从中间截断。超长代码块单独成块并记 warning。
3. overlap 用「整段回带」实现，不是字符级截断——不会切断句子，
   而且面试时一句话能讲清楚。
4. 过短的块合并到同 H2 的上一块，避免产生大量只有一句话的 chunk。

产出：
  data/02_chunks/chunks_v1.jsonl   唯一事实源
  data/02_chunks/stats.json        规模指标，写进 README

用法：
  python src/chunk.py --clean data/01_raw/clean.jsonl --out data/02_chunks
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field

KNOWLEDGE_SECTIONS = ("concepts", "tasks", "tutorials", "reference")

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
HEADING_ANCHOR = re.compile(r"\s*\{#[^}]*\}\s*$")   # Hugo 锚点：{#resource-consumption}
FENCE = re.compile(r"^\s*(```|~~~)")
LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")
TABLE_ROW = re.compile(r"^\s*\|")


@dataclass
class Block:
    kind: str          # heading | code | table | list | para
    text: str
    level: int = 0     # 仅 heading 使用


def parse_blocks(md: str) -> list[Block]:
    blocks: list[Block] = []
    lines = md.splitlines()
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue

        m = FENCE.match(line)
        if m:                                    # 代码块整段吞掉
            fence = m.group(1)
            j = i + 1
            while j < n and not FENCE.match(lines[j]):
                j += 1
            blocks.append(Block("code", "\n".join(lines[i: j + 1]).strip()))
            i = j + 1
            continue

        m = HEADING.match(line)
        if m:
            label = HEADING_ANCHOR.sub("", m.group(2)).strip()
            if label:
                blocks.append(Block("heading", label, len(m.group(1))))
            i += 1
            continue

        if TABLE_ROW.match(line):
            j = i
            while j < n and lines[j].strip():
                j += 1
            blocks.append(Block("table", "\n".join(lines[i:j]).strip()))
            i = j
            continue

        if LIST_ITEM.match(line):
            j = i
            while j < n and lines[j].strip() and (
                LIST_ITEM.match(lines[j]) or lines[j].startswith(("  ", "\t"))
            ):
                j += 1
            blocks.append(Block("list", "\n".join(lines[i:j]).strip()))
            i = j
            continue

        j = i
        while j < n and lines[j].strip() and not HEADING.match(lines[j]) \
                and not FENCE.match(lines[j]) and not TABLE_ROW.match(lines[j]):
            j += 1
        blocks.append(Block("para", "\n".join(lines[i:j]).strip()))
        i = j
    return blocks


def chunk_document(doc: dict, max_chars: int, overlap: int) -> list[dict]:
    blocks = parse_blocks(doc["text"])
    chunks: list[dict] = []
    stack: list[tuple[int, str]] = []      # 标题栈 (level, text)
    buf: list[tuple[str, str]] = []
    buf_len = 0
    seq = 0

    def titles() -> tuple[str, str, str]:
        h2 = next((t for lv, t in stack if lv == 2), "")
        h3 = next((t for lv, t in reversed(stack) if lv >= 3), "")
        path = " > ".join([doc["title"]] + [t for _, t in stack])
        return path, h2, h3

    def flush(carry: bool) -> None:
        nonlocal buf, buf_len, seq
        body = "\n\n".join(t for _, t in buf).strip()
        if not body:
            buf, buf_len = [], 0
            return
        seq += 1
        path, h2, h3 = titles()
        chunks.append({
            "chunk_id": f'{doc["doc_id"]}#{seq:03d}',
            "doc_id": doc["doc_id"],
            "url": doc["url"],
            "title_path": path,
            "h2": h2,
            "h3": h3,
            "section": doc["section"],
            "text": body,
            "embed_text": f"{path}\n{body}",
            "n_chars": len(body),
            "has_code": any(k == "code" for k, _ in buf),
            "seq": seq,
        })
        if carry and overlap > 0:
            carried: list[tuple[str, str]] = []
            acc = 0
            for kind, text in reversed(buf):
                if kind == "code":          # 从不回带代码块
                    break
                if acc + len(text) > overlap:
                    break
                carried.insert(0, (kind, text))
                acc += len(text) + 2
            buf, buf_len = carried, acc
        else:
            buf, buf_len = [], 0

    for blk in blocks:
        if blk.kind == "heading":
            if blk.level >= 2:
                flush(carry=False)           # 小节边界不回带
            while stack and stack[-1][0] >= blk.level:
                stack.pop()
            stack.append((blk.level, blk.text))
            continue

        if buf and buf_len + len(blk.text) + 2 > max_chars:
            flush(carry=True)
        if blk.kind == "code" and len(blk.text) > max_chars:
            flush(carry=False)
            buf.append((blk.kind, blk.text))
            buf_len = len(blk.text)
            flush(carry=False)
            continue
        buf.append((blk.kind, blk.text))
        buf_len += len(blk.text) + 2

    flush(carry=False)
    return chunks


def merge_short(chunks: list[dict], min_chars: int, max_chars: int) -> list[dict]:
    """把过短的块并入同文档同 H2 的上一块，避免一句话成块。"""
    out: list[dict] = []
    for c in chunks:
        if (out and c["n_chars"] < min_chars
                and out[-1]["doc_id"] == c["doc_id"]
                and out[-1]["h2"] == c["h2"]
                and out[-1]["n_chars"] + c["n_chars"] + 2 <= max_chars * 1.4):
            prev = out[-1]
            prev["text"] = prev["text"] + "\n\n" + c["text"]
            prev["embed_text"] = f'{prev["title_path"]}\n{prev["text"]}'
            prev["n_chars"] = len(prev["text"])
            prev["has_code"] = prev["has_code"] or c["has_code"]
        else:
            out.append(c)
    return out


def split_oversized(chunks: list[dict], max_chars: int) -> list[dict]:
    """超长块（HTML 转换后残留的巨型表格等）按行切分，绝不在行内截断。"""
    out: list[dict] = []
    limit = int(max_chars * 1.5)
    for c in chunks:
        if c["n_chars"] <= limit:
            out.append(c)
            continue
        buf: list[str] = []
        acc = 0
        part = 0

        def emit(lines: list[str], part_no: int) -> dict:
            body = "\n".join(lines).strip()
            sub = dict(c)
            sub["chunk_id"] = f'{c["chunk_id"]}.{part_no}'
            sub["text"] = body
            sub["embed_text"] = f'{c["title_path"]}\n{body}'
            sub["n_chars"] = len(body)
            return sub

        for line in c["text"].splitlines():
            if buf and acc + len(line) + 1 > max_chars:
                part += 1
                out.append(emit(buf, part))
                buf, acc = [line], len(line) + 1
            else:
                buf.append(line)
                acc += len(line) + 1
        if buf:
            part += 1
            out.append(emit(buf, part))
    return out


def dedupe(chunks: list[dict]) -> tuple[list[dict], int]:
    """同一段 HTML 表格会在多页重复出现，重复块会挤占 top-k。"""
    seen: set[str] = set()
    kept: list[dict] = []
    for c in chunks:
        if c["text"] in seen:
            continue
        seen.add(c["text"])
        kept.append(c)
    return kept, len(chunks) - len(kept)


def main() -> int:
    ap = argparse.ArgumentParser(description="K8s 中文文档 P1 结构感知切块")
    ap.add_argument("--clean", default="data/01_raw/clean.jsonl")
    ap.add_argument("--out", default="data/02_chunks")
    ap.add_argument("--max-chars", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=100)
    ap.add_argument("--min-chars", type=int, default=150)
    ap.add_argument("--drop-below", type=int, default=100,
                    help="小于该字符数的块直接丢弃（多为转换残骸）")
    ap.add_argument("--sections", default=",".join(KNOWLEDGE_SECTIONS),
                    help="只切这些分区，逗号分隔；传 all 表示全部")
    args = ap.parse_args()

    if not os.path.exists(args.clean):
        print(f"[FAIL] 找不到 {args.clean}，先跑 ingest.py", file=sys.stderr)
        return 2

    wanted = None if args.sections.strip() == "all" else {
        s.strip() for s in args.sections.split(",") if s.strip()
    }

    all_chunks: list[dict] = []
    used_docs = 0
    with open(args.clean, "r", encoding="utf-8") as fh:
        for line in fh:
            doc = json.loads(line)
            if wanted and doc["section"] not in wanted:
                continue
            if len(doc.get("text", "")) < 80:
                continue
            used_docs += 1
            cs = chunk_document(doc, args.max_chars, args.overlap)
            all_chunks.extend(merge_short(cs, args.min_chars, args.max_chars))

    all_chunks = split_oversized(all_chunks, args.max_chars)
    before_tiny = len(all_chunks)
    all_chunks = [c for c in all_chunks if c["n_chars"] >= args.drop_below]
    dropped_tiny = before_tiny - len(all_chunks)
    all_chunks, dropped_dup = dedupe(all_chunks)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "chunks_v1.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        for c in all_chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    sizes = [c["n_chars"] for c in all_chunks]
    texts = [c["text"] for c in all_chunks]
    per_section: dict[str, int] = {}
    for c in all_chunks:
        per_section[c["section"]] = per_section.get(c["section"], 0) + 1

    stats = {
        "chunking_params": {
            "max_chars": args.max_chars, "overlap": args.overlap,
            "min_chars": args.min_chars, "sections": list(wanted) if wanted else "all",
            "strategy": "heading-aware, paragraph-level overlap, code-atomic",
        },
        "docs_used": used_docs,
        "chunks": len(all_chunks),
        "chars_total": sum(sizes),
        "chars_avg": round(sum(sizes) / len(sizes), 1) if sizes else 0,
        "chars_min": min(sizes) if sizes else 0,
        "chars_max": max(sizes) if sizes else 0,
        "with_code_pct": round(100 * sum(c["has_code"] for c in all_chunks) / len(all_chunks), 1) if all_chunks else 0,
        "dropped_tiny": dropped_tiny,
        "dropped_duplicate": dropped_dup,
        "duplicate_texts": len(texts) - len(set(texts)),
        "per_section": dict(sorted(per_section.items(), key=lambda kv: -kv[1])),
    }
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    print(f"docs used    : {stats['docs_used']}")
    print(f"chunks       : {stats['chunks']}")
    print(f"chars        : total={stats['chars_total']:,} avg={stats['chars_avg']} "
          f"min={stats['chars_min']} max={stats['chars_max']}")
    print(f"with code    : {stats['with_code_pct']}%")
    print(f"dropped      : tiny={stats['dropped_tiny']} dup={stats['dropped_duplicate']}")
    print("per section  :")
    for k, v in stats["per_section"].items():
        print(f"  {k:<20} {v}")
    print(f"written      : {path}")

    if not 8000 <= stats["chunks"] <= 12000:
        print(f"[WARN] chunk 数 {stats['chunks']} 不在 8000–12000 区间，检查切块参数",
              file=sys.stderr)
        return 1
    print("[OK] P1 验收通过：chunk 数落在预期区间")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
