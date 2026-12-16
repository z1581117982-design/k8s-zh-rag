#!/usr/bin/env python3
"""服务层：把 CLI 的检索/生成逻辑收敛成可复用的纯函数。

为什么要单独一层：CLI（ask.py）只关心打印，窗口版关心的是"能不能把结果拆成
可渲染的结构 + 能不能把耗时拆开显示"。两层混在一起的直接后果是——
改界面就得动检索代码，改检索又得回归界面。

三条硬约束（都来自 8G 显存这个事实）：
  1. 模型是单例，进程内只加载一次；并发请求必须串行，否则两个 2.3G 模型同时
     进出显存直接 OOM。
  2. 加载是慢的（15-40s），所以必须能上报进度，否则首屏看起来像卡死。
  3. 生成失败不能伪装成"拒答"——拒答是一个产品状态，报错是另一个。
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generate import SYSTEM_PROMPT, build_context, call_llm  # noqa: E402
from keys import load_api_key                                # noqa: E402
from retrieve import HybridRetriever                         # noqa: E402

DEFAULT_K = 6
DEFAULT_MIN_DENSE = 0.35
RERANK_POOL = 40          # 混合检索取前 40，再交给重排挑出最终的 k 条

_state: dict = {
    "retriever": None,
    "reranker": None,
    "lock": threading.Lock(),       # 串行化 GPU 推理
    "stage": "idle",
    "error": None,
    "loaded_at": None,
    "query_count": 0,
}


def status() -> dict:
    return {
        "stage": _state["stage"],
        "error": _state["error"],
        "loaded_at": _state["loaded_at"],
        "query_count": _state["query_count"],
    }


def load(retriever_kwargs: dict | None = None) -> HybridRetriever:
    """加载检索器（幂等）。第一次调用会读 bge-m3，约 15-40 秒。"""
    if _state["retriever"] is not None:
        return _state["retriever"]
    _state["stage"] = "loading_index"
    r = HybridRetriever(**(retriever_kwargs or {}))
    _state["retriever"] = r

    # 预热：把 bge-m3 真正推上卡并跑一次前向。
    # 不做这一步，第一个用户的问题要吃 15-20 秒的加载延迟——
    # 加载期由启动遮罩承担，比让第一句话转圈好得多。
    _state["stage"] = "warming_up"
    try:
        r.search("预热查询", k=1)
    except Exception as exc:                          # noqa: BLE001
        print(f"[core] 预热失败: {type(exc).__name__}: {exc}", file=sys.stderr)

    # 加载重排模型。评测里 hybrid+rerank 是最好的一组（R@5 0.9231），
    # 之前服务里只接了 hybrid，和评测口径不一致——这里补上。
    # 两个 fp16 模型各约 1.1G 权重，8G 卡能共存；万一显存不够就降级为不重排，
    # 不能让整个服务起不来。
    _state["stage"] = "loading_reranker"
    try:
        from rerank import Reranker
        rr = Reranker()
        rr.score("预热", ["预热"])
        _state["reranker"] = rr
    except Exception as exc:                          # noqa: BLE001
        _state["reranker"] = None
        print(f"[core] reranker 加载失败，降级为不重排：{type(exc).__name__}: {exc}",
              file=sys.stderr)

    _state["stage"] = "ready"
    _state["loaded_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return r


def get() -> HybridRetriever:
    if _state["retriever"] is None:
        raise RuntimeError("retriever 尚未加载，先调用 load()")
    return _state["retriever"]


def health() -> dict:
    st = status()
    st["chunks"] = len(_state["retriever"].chunks) if _state["retriever"] else 0
    st["key_loaded"] = bool(load_api_key(required=False))
    return st


def ask(query: str, k: int = DEFAULT_K, mode: str = "hybrid",
        min_dense: float = DEFAULT_MIN_DENSE) -> dict:
    """一次完整问答，返回可序列化结构（含耗时拆解）。"""
    t0 = time.time()
    r = get()

    with _state["lock"]:
        hits = r.search(query, k=k, mode=mode)
        t_retrieve = time.time() - t0

        top_dense = max((h["dense_sim"] or 0.0) for h in hits) if hits else 0.0
        base = {
            "query": query,
            "hits": hits,
            "top_dense": round(top_dense, 4),
            "timing": {"retrieve_ms": int(t_retrieve * 1000)},
        }

        if not hits:
            return {**base, "answer": "文档中没有找到与这个问题相关的内容。",
                    "refused": True, "partial": False, "reason": "no_hits",
                    "citations": []}

        # 硬闸：只拦明显域外，不承担主要拒答职责（见 PLAN.md 4.2）
        if mode != "sparse" and top_dense < min_dense:
            return {**base, "answer": "文档中没有找到与这个问题相关的内容。",
                    "refused": True, "partial": False,
                    "reason": f"low_similarity({top_dense:.3f} < {min_dense})",
                    "citations": []}

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"【资料】\n{build_context(hits)}\n\n【问题】\n{query}"},
        ]
        t1 = time.time()
        try:
            key = load_api_key()
        except Exception as exc:                      # noqa: BLE001
            return {**base, "answer": "", "refused": False, "partial": False,
                    "reason": f"key_error: {exc}", "citations": [], "error": True}

        try:
            data = call_llm(messages, key)
        except Exception as exc:                      # noqa: BLE001
            # 报错不等于拒答，必须让前端分开渲染
            return {**base, "answer": "", "refused": False, "partial": False,
                    "reason": f"llm_error: {exc}", "citations": [],
                    "error": True,
                    "timing": {**base["timing"],
                               "generate_ms": int((time.time() - t1) * 1000)}}

    from generate import CITE
    text = data["choices"][0]["message"]["content"].strip()
    cited = sorted({int(n) for n in CITE.findall(text) if 1 <= int(n) <= len(hits)})
    citations = [{"n": n, **{kk: hits[n - 1][kk] for kk in
                             ("chunk_id", "url", "title_path")}} for n in cited]

    said_missing = "没有找到" in text
    refused = said_missing and not cited
    partial = said_missing and bool(cited)

    _state["query_count"] += 1
    return {
        **base,
        "answer": text,
        "citations": citations,
        "refused": refused,
        "partial": partial,
        "reason": "llm_declined" if refused else ("partial" if partial else "answered"),
        "usage": data.get("usage", {}),
        "timing": {**base["timing"],
                   "generate_ms": int((time.time() - t1) * 1000),
                   "total_ms": int((time.time() - t0) * 1000)},
    }


def retrieve_only(query: str, k: int = DEFAULT_K, mode: str = "hybrid",
                  min_dense: float = DEFAULT_MIN_DENSE) -> dict:
    """只做检索 + 硬闸判定，不调 LLM。

    单独拆出来是因为流式接口要先把 citations 发给前端，再开始吐 token——
    如果等生成完再给引用，用户会先盯着空白 5 秒。
    """
    import time as _t
    t0 = _t.time()
    r = get()
    rr = _state.get("reranker")

    # 先多召回一些，再交给重排收口；没有 reranker 时退化成原始的 k 条
    pool = RERANK_POOL if rr is not None else k
    hits = r.search(query, k=pool, mode=mode)
    if rr is not None and hits:
        try:
            hits, _ = rr.rank(query, hits, top_n=k)
        except Exception as exc:                      # noqa: BLE001
            print(f"[core] 重排失败，用原始排序：{type(exc).__name__}: {exc}",
                  file=sys.stderr)
            hits = hits[:k]
    else:
        hits = hits[:k]

    top_dense = max((h["dense_sim"] or 0.0) for h in hits) if hits else 0.0
    out = {
        "query": query, "hits": hits, "top_dense": round(top_dense, 4),
        "retrieve_ms": int((_t.time() - t0) * 1000),
    }
    if not hits:
        out.update(gate="no_hits", message="文档中没有找到与这个问题相关的内容。")
    elif mode != "sparse" and top_dense < min_dense:
        out.update(gate="low_similarity",
                   message="文档中没有找到与这个问题相关的内容。")
    else:
        out["gate"] = "pass"
    return out


def stream_generate(query: str, hits: list[dict]):
    """同步生成器：逐段产出 token。调用方负责放到线程里跑。"""
    try:
        key = load_api_key()
    except Exception as exc:                          # noqa: BLE001
        raise RuntimeError(f"key_error: {exc}") from exc
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",
         "content": f"【资料】\n{build_context(hits)}\n\n【问题】\n{query}"},
    ]
    from generate import call_llm_stream
    yield from call_llm_stream(messages, key)


def finalize(text: str, hits: list[dict]) -> dict:
    """把完整答案解析成引用与三态结论。流式和一次性共用同一套判定。"""
    from generate import CITE
    cited = sorted({int(n) for n in CITE.findall(text) if 1 <= int(n) <= len(hits)})
    citations = [{"n": n, **{kk: hits[n - 1][kk] for kk in
                             ("chunk_id", "url", "title_path")}} for n in cited]
    said_missing = "没有找到" in text
    refused = said_missing and not cited
    partial = said_missing and bool(cited)
    return {
        "citations": citations,
        "refused": refused,
        "partial": partial,
        "status": "refused" if refused else ("partial" if partial else "ok"),
    }


# ---------------------------------------------------------------- 看板数据
def dashboard() -> dict:
    """首屏证据面板：评测集分布 + 四组消融。读不到就返回空，不影响问答。"""
    out: dict = {"eval": None, "ablation": None}
    qpath = os.path.join(ROOT, "eval", "queries_dev.jsonl")
    if os.path.exists(qpath):
        rows = [json.loads(line) for line in open(qpath, encoding="utf-8")]
        out["eval"] = {
            "total": len(rows),
            "answerable": sum(1 for r in rows if r["level"] != "unanswerable"),
            "unanswerable": sum(1 for r in rows if r["level"] == "unanswerable"),
            "reviewed": sum(1 for r in rows if r.get("reviewed")),
            "dropped": sum(1 for r in rows if r.get("verdict") == "drop"),
        }
    bpath = os.path.join(ROOT, "artifacts", "baseline.json")
    if os.path.exists(bpath):
        with open(bpath, encoding="utf-8") as fh:
            out["ablation"] = json.load(fh).get("summary")
    return out


def warmup_sync() -> None:
    """pywebview 里在子线程调用，避免窗口线程被模型加载卡住。"""
    try:
        load()
    except Exception as exc:                          # noqa: BLE001
        _state["error"] = f"{type(exc).__name__}: {exc}"
        _state["stage"] = "error"
