#!/usr/bin/env python3
"""P2 生成：把检索结果变成带引用的答案，并在证据不足时拒答。

拒答有**两道闸**，不能只靠 prompt：
  第一道（硬闸）：稠密相似度 top1 < 阈值时根本不调模型。省成本，也避免模型
                 在零相关资料上强行作答——prompt 里写「不要编造」是不可靠的。
  第二道（软闸）：prompt 要求「资料不足就直说」，模型仍有最终裁决权。
只做第二道是最常见也最容易翻车的设计。

引用不是装饰：每个结论后面的 [n] 都能通过 citations 回填到真实 url，
这是「可验证」和「看起来很像」的分界线。

用法：
  python src/generate.py "Pod 驱逐的触发条件有哪些"
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from keys import load_api_key, mask  # noqa: E402
from retrieve import HybridRetriever  # noqa: E402

API_BASE = "https://api.deepseek.com"
MODEL = "deepseek-chat"
CITE = re.compile(r"\[(\d{1,2})\]")

SYSTEM_PROMPT = """你是 Kubernetes 中文文档的问答助手。规则：

1. 只能依据用户提供的【资料】回答，不得引入资料之外的知识。
2. 每个事实性结论后面必须标注出处编号，格式为 [1]、[2]，可多个。
3. 如果资料不足以回答问题，直接回答「文档中没有找到与这个问题相关的内容」，
   并说明缺什么。不要猜测，不要用常识补全。
4. 用简体中文，直接给结论，不要复述问题。
5. 涉及命令或配置项时保留原文写法（如 `kubectl drain`、`--pod-eviction-timeout`）。"""


def build_context(hits: list[dict]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(
            f"[{i}] 出处：{h['title_path']}\n"
            f"URL：{h['url']}\n"
            f"正文：\n{h['text']}"
        )
    return "\n\n".join(blocks)


def call_llm_stream(messages: list[dict], key: str, model: str = MODEL,
                    temperature: float = 0.1, max_tokens: int = 800,
                    timeout: int = 120):
    """流式调用：逐段 yield 文本增量。

    为什么要流式：非流式下用户要盯着空白 5-8 秒，窗口版看起来就像卡死。
    流开始后一律返回 200，业务状态通过 done 事件传递。
    """
    payload = {
        "model": model, "messages": messages, "temperature": temperature,
        "max_tokens": max_tokens, "stream": True,
    }
    with requests.post(
        f"{API_BASE}/chat/completions",
        headers={"Authorization": f"Bearer {key}",
                 "Content-Type": "application/json"},
        json=payload, timeout=timeout, stream=True,
    ) as resp:
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        for raw in resp.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data: "):
                continue
            chunk = raw[6:]
            if chunk.strip() == "[DONE]":
                break
            try:
                obj = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            piece = delta.get("content")
            if piece:
                yield piece


def call_llm(messages: list[dict], key: str, model: str = MODEL,
             temperature: float = 0.1, max_tokens: int = 800,
             timeout: int = 60) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    last_err = None
    for attempt in range(3):
        try:
            resp = requests.post(
                f"{API_BASE}/chat/completions",
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json"},
                json=payload, timeout=timeout,
            )
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (429, 500, 502, 503):
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        except requests.RequestException as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(2 ** attempt)
    raise RuntimeError(f"LLM 调用失败：{last_err}")


def answer(query: str, retriever: HybridRetriever, k: int = 6,
           min_dense: float = 0.35, mode: str = "hybrid") -> dict:
    hits = retriever.search(query, k=k, mode=mode)
    if not hits:
        return {"answer": "文档中没有找到与这个问题相关的内容。", "refused": True,
                "reason": "no_hits", "citations": [], "hits": []}

    top_dense = max((h["dense_sim"] or 0.0) for h in hits)
    if mode != "sparse" and top_dense < min_dense:
        return {
            "answer": "文档中没有找到与这个问题相关的内容。",
            "refused": True,
            "reason": f"low_similarity({top_dense:.3f} < {min_dense})",
            "citations": [], "hits": hits,
        }

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content":
            f"【资料】\n{build_context(hits)}\n\n【问题】\n{query}"},
    ]
    key = load_api_key()
    data = call_llm(messages, key)
    text = data["choices"][0]["message"]["content"].strip()

    cited = sorted({int(n) for n in CITE.findall(text) if 1 <= int(n) <= len(hits)})
    citations = [{"n": n, **{kk: hits[n - 1][kk] for kk in
                             ("chunk_id", "url", "title_path")}} for n in cited]

    # 三态而不是二态：模型可能「明确说资料里没有，但给相邻内容」。
    # 把它算成 answered 会虚高答案质量，算成 refused 会虚高拒答率 —— 两种都会污染 P3 的指标。
    said_missing = "没有找到" in text
    refused = said_missing and not cited
    partial = said_missing and bool(cited)
    reason = "llm_declined" if refused else ("partial" if partial else "answered")

    return {
        "answer": text,
        "refused": refused,
        "partial": partial,
        "reason": reason,
        "citations": citations,
        "hits": hits,
        "usage": data.get("usage", {}),
        "model": data.get("model"),
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    query = " ".join(sys.argv[1:]) or "Pod 驱逐的触发条件有哪些"
    print(f"[keys] {mask(load_api_key(required=False))}", file=sys.stderr)

    r = HybridRetriever()
    out = answer(query, r)

    print("=" * 78)
    print(f"Q: {query}\n")
    print(out["answer"])
    if out["citations"]:
        print("\n--- 引用 ---")
        for c in out["citations"]:
            print(f"  [{c['n']}] {c['title_path']}\n      {c['url']}")
    print(f"\nrefused={out['refused']} reason={out['reason']} "
          f"usage={out.get('usage', {})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
