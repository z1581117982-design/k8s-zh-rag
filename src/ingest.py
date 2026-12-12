#!/usr/bin/env python3
"""P0 语料固化：把 Kubernetes 中文文档站解析成 manifest + 清洗后的正文。

为什么需要这一步（不必跳过的理由）：
1. 这批文档逐段内嵌英文原文，形式是 HTML 注释 <!-- ... -->。实测占全部字符的 57%。
   不剥离的话检索会被英文重复污染，引用里也会露出英文。
2. Hugo 短代码 {{< glossary_tooltip ... >}} 是模板指令，不是内容。
3. front matter 里的 title 是唯一可靠的标题来源，但 140 个文件没有 front matter，
   需要回退到 H1 或文件名。

产出：
  data/01_raw/manifest.json   语料指纹：commit、文件数、每文件 sha256、分区计数
  data/01_raw/clean.jsonl     清洗后的正文，一行一篇，供 chunk.py 消费

用法：
  python src/ingest.py --root ../_tmp/k8s-website/content/zh-cn/docs
"""
from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field

BASE_URL = "https://kubernetes.io/zh-cn"
# 属于「正文知识」的分区；contribute/setup/home 是元文档，默认不进检索库
KNOWLEDGE_SECTIONS = ("concepts", "tasks", "tutorials", "reference")

FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.S)
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
HUGO_SHORTCODE = re.compile(r"\{\{[<%]-?.*?-?[>%]\}\}", re.S)
MD_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
MD_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
BOLD_STAR = re.compile(r"\*\*(.+?)\*\*")
ITALIC_UNDER = re.compile(r"(?<![\w`])_([^_\n]+)_(?![\w`])")
BLANK_RUN = re.compile(r"\n{3,}")
H1 = re.compile(r"^#\s+(.+?)\s*$", re.M)
YAML_LINE = re.compile(r"^([A-Za-z_][\w-]*):\s*(.*)$")

# reference/ 分区是 Go 结构体自动生成的 HTML，要转成 markdown 才能和其余文档同构
RE_PRE = re.compile(r"<pre\b[^>]*>(.*?)</pre>", re.S | re.I)
RE_HEAD = re.compile(r"<h([1-6])\b[^>]*>(.*?)</h\1>", re.S | re.I)
RE_LI_OPEN = re.compile(r"<li\b[^>]*>", re.I)
RE_LI_CLOSE = re.compile(r"</li\s*>", re.I)
RE_LIST_WRAP = re.compile(r"</?(?:ul|ol)\b[^>]*>", re.I)
RE_PARA = re.compile(r"</?(?:p|div|section|blockquote)\b[^>]*>", re.I)
RE_BR = re.compile(r"<br\s*/?>", re.I)
RE_CODE = re.compile(r"</?code\b[^>]*>", re.I)
RE_CELL = re.compile(r"</?(?:tr|td|th)\b[^>]*>", re.I)
RE_TABLE = re.compile(r"</?table\b[^>]*>", re.I)
# 只清「已知的 HTML 标签」。不能写成 </?[A-Za-z][^>]*> ——那会把 <node-name> 这类
# 命令占位符一起吃掉，而占位符正是技术文档里最重要的检索信号之一。
HTML_TAG_NAMES = (
    "a|b|i|em|strong|span|sup|sub|tt|br|p|div|li|ul|ol|dl|dt|dd|table|thead|tbody"
    "|tr|td|th|h[1-6]|pre|code|blockquote|section|img|hr|small|font"
)
RE_ANY_TAG = re.compile(r"</?(?:%s)\b[^>]*>" % HTML_TAG_NAMES, re.I)
RE_COMMENT_LEFTOVER = re.compile(r"(?m)^[ \t]*--?>[ \t]*$")
# Mermaid 是图表 DSL（graph TD / A --> B），对检索是噪声，且会被误判成注释残骸
RE_MERMAID = re.compile(r"```mermaid\s*\n.*?\n```", re.S)


@dataclass
class Doc:
    doc_id: str
    url: str
    title: str
    description: str
    content_type: str
    section: str
    source_path: str
    sha256: str
    chars_raw: int
    chars_clean: int
    text: str = field(repr=False, default="")


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read()


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_front_matter(text: str) -> dict[str, str]:
    """极简 YAML 解析：只取顶层标量，够用且不引入 PyYAML 依赖。"""
    meta: dict[str, str] = {}
    m = FRONT_MATTER.match(text)
    if not m:
        return meta
    in_block = False
    for raw in m.group(1).splitlines():
        if in_block:
            continue
        if raw.startswith((" ", "\t", "-")):
            continue
        line = YAML_LINE.match(raw.strip())
        if not line:
            continue
        key, val = line.group(1), line.group(2).strip()
        if val in ("|", ">", "|-", ">-"):
            in_block = True
            continue
        meta[key] = val.strip("'\"")
    return meta


def normalize_inline(text: str) -> str:
    """去掉只对渲染有意义、对检索是噪声的标记，保留行内 code 的反引号。"""
    text = MD_IMAGE.sub(r"\1", text)
    text = MD_LINK.sub(r"\1", text)
    text = BOLD_STAR.sub(r"\1", text)
    text = ITALIC_UNDER.sub(r"\1", text)
    return text


def strip_front_matter(raw: str) -> str:
    text = raw.lstrip("\ufeff \t\r\n")
    if FRONT_MATTER.match(text):
        return FRONT_MATTER.sub("", text, count=1)
    if text.startswith("---"):                     # 极少数文件缺少结尾换行
        lines = text.splitlines()
        for idx in range(1, min(len(lines), 60)):
            if lines[idx].strip() in ("---", "..."):
                return "\n".join(lines[idx + 1:])
    return text


def html_to_markdown(text: str) -> str:
    """把自动生成的 HTML 文档转成与手写文档同构的 markdown。"""
    def pre_block(m: re.Match) -> str:
        inner = RE_ANY_TAG.sub("", m.group(1))
        return "\n```\n" + html_lib.unescape(inner).strip() + "\n```\n"

    def head_block(m: re.Match) -> str:
        level = int(m.group(1))
        label = RE_ANY_TAG.sub("", m.group(2)).strip()
        return f"\n{'#' * level} {label}\n"

    text = RE_PRE.sub(pre_block, text)
    text = RE_HEAD.sub(head_block, text)
    text = RE_LI_OPEN.sub("\n- ", text)
    text = RE_LI_CLOSE.sub("", text)
    text = RE_LIST_WRAP.sub("\n", text)
    text = RE_PARA.sub("\n\n", text)
    text = RE_BR.sub("\n", text)
    text = RE_CODE.sub("`", text)
    text = RE_CELL.sub(" | ", text)
    text = RE_TABLE.sub("\n", text)
    text = RE_ANY_TAG.sub("", text)                # 兜底：清掉剩余标签
    return html_lib.unescape(text)


def clean_body(raw: str) -> str:
    body = strip_front_matter(raw)
    body = HTML_COMMENT.sub("", body)      # 剥离内嵌英文原文，收益最大的这一步
    body = HUGO_SHORTCODE.sub("", body)
    body = RE_MERMAID.sub("", body)
    body = html_to_markdown(body)
    body = RE_COMMENT_LEFTOVER.sub("", body)   # 未闭合注释的残骸
    body = normalize_inline(body)
    body = "\n".join(ln.rstrip() for ln in body.splitlines())
    body = BLANK_RUN.sub("\n\n", body)
    return body.strip() + "\n"


def derive_identity(rel_path: str) -> tuple[str, str]:
    """content/.../docs/concepts/pods/_index.md -> doc_id, url"""
    stem = rel_path.replace("\\", "/")[:-3]  # 去掉 .md
    if stem.endswith("/_index"):
        stem = stem[: -len("/_index")]
    elif stem == "_index":
        stem = ""
    url = f"{BASE_URL}/docs/{stem}/" if stem else f"{BASE_URL}/docs/"
    return stem, url


def resolve_title(meta: dict[str, str], body: str, rel_path: str) -> str:
    if meta.get("title"):
        return meta["title"].strip()
    m = H1.search(body)
    if m:
        return m.group(1).strip()
    return os.path.basename(rel_path)[:-3]


def git_commit(path: str) -> str:
    for probe in (path, os.path.dirname(path)):
        try:
            out = subprocess.run(
                ["git", "-C", probe, "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=10,
            )
            if out.returncode == 0:
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            continue
    return "unknown"


def collect(root: str) -> tuple[list[Doc], dict[str, int]]:
    docs: list[Doc] = []
    section_counts: dict[str, int] = {}
    for dirpath, _, filenames in os.walk(root):
        for name in sorted(filenames):
            if not name.endswith(".md"):
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace("\\", "/")
            raw_bytes = open(full, "rb").read()
            raw = raw_bytes.decode("utf-8", errors="replace")

            meta = parse_front_matter(raw)
            body = clean_body(raw)
            doc_id, url = derive_identity(rel)
            section = rel.split("/")[0] if "/" in rel else "__root__"

            section_counts[section] = section_counts.get(section, 0) + 1
            docs.append(
                Doc(
                    doc_id=doc_id,
                    url=url,
                    title=resolve_title(meta, body, rel),
                    description=meta.get("description", ""),
                    content_type=meta.get("content_type", ""),
                    section=section,
                    source_path=f"content/zh-cn/docs/{rel}",
                    sha256=sha256_of(raw_bytes),
                    chars_raw=len(raw),
                    chars_clean=len(body),
                    text=body,
                )
            )
    docs.sort(key=lambda d: d.doc_id)
    return docs, section_counts


def main() -> int:
    ap = argparse.ArgumentParser(description="K8s 中文文档 P0 语料固化")
    ap.add_argument("--root", required=True, help="content/zh-cn/docs 目录")
    ap.add_argument("--out", default="data/01_raw", help="输出目录")
    ap.add_argument("--expect-files", type=int, default=1697,
                    help="期望文件数，对不上会报错（默认按 81c1bdf 这一版）")
    args = ap.parse_args()

    if not os.path.isdir(args.root):
        print(f"[FAIL] 语料目录不存在: {args.root}", file=sys.stderr)
        return 2

    docs, section_counts = collect(args.root)
    os.makedirs(args.out, exist_ok=True)

    manifest = {
        "source_root": os.path.abspath(args.root),
        "repo_commit": git_commit(args.root),
        "generated_at": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
        "license": "CC BY 4.0 (https://github.com/kubernetes/website/blob/main/LICENSE)",
        "base_url": BASE_URL,
        "file_count": len(docs),
        "chars_raw": sum(d.chars_raw for d in docs),
        "chars_clean": sum(d.chars_clean for d in docs),
        "sections": dict(sorted(section_counts.items(), key=lambda kv: -kv[1])),
        "knowledge_sections": list(KNOWLEDGE_SECTIONS),
        "files": [
            {
                "doc_id": d.doc_id, "url": d.url, "title": d.title,
                "section": d.section, "sha256": d.sha256,
                "chars_raw": d.chars_raw, "chars_clean": d.chars_clean,
                "source_path": d.source_path,
            }
            for d in docs
        ],
    }

    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)

    with open(os.path.join(args.out, "clean.jsonl"), "w", encoding="utf-8") as fh:
        for d in docs:
            payload = asdict(d)
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    strip_pct = (1 - manifest["chars_clean"] / manifest["chars_raw"]) * 100
    print(f"commit      : {manifest['repo_commit']}")
    print(f"files       : {len(docs)}")
    print(f"chars raw   : {manifest['chars_raw']:,}")
    print(f"chars clean : {manifest['chars_clean']:,}  (剥离 {strip_pct:.1f}%)")
    print("sections:")
    for k, v in manifest["sections"].items():
        print(f"  {k:<20} {v}")
    print(f"manifest    : {os.path.join(args.out, 'manifest.json')}")
    print(f"clean       : {os.path.join(args.out, 'clean.jsonl')}")

    if len(docs) != args.expect_files:
        print(f"[FAIL] 文件数 {len(docs)} != 期望 {args.expect_files}", file=sys.stderr)
        return 1
    print("[OK] P0 验收通过：文件数与期望一致")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
