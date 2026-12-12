#!/usr/bin/env python3
"""FastAPI 服务层：给窗口版和浏览器版共用。

三条设计决定（都是踩过坑才定的）：
  1. 模型在 lifespan 里加载，挂在 app 上，**不在 import 时加载**——否则窗口线程
     会被 import 卡住，用户看到的是白屏。
  2. 流式用 SSE，一个流里分三种事件：citations（先到）→ token（多个）→ done。
     拆成两个接口的话，前端要自己用 request_id 关联，生成失败时还会出现
     "有引用没有答案"的孤儿状态。
  3. GPU 推理串行（8G 显存容纳不下两个并发请求），但**不把 LLM 锁进去**——
     LLM 是网络 IO，不占显存，两个请求的生成段可以重叠。
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import core                                                  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "index.html")

GPU_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")

# 前端心跳时间戳。桌面壳靠它判断"窗口还开着吗"——
# Edge/Chrome 的启动器进程会立刻退出，拿不到真实窗口的生命周期。
LAST_SEEN = {"t": 0.0}

app = FastAPI(title="K8s 中文文档 RAG", docs_url=None, redoc_url=None)


def _load_in_background() -> None:
    try:
        core.load()
    except Exception as exc:                                  # noqa: BLE001
        print(f"[boot] 加载失败: {type(exc).__name__}: {exc}", file=sys.stderr)


@app.on_event("startup")
async def _startup() -> None:
    threading.Thread(target=_load_in_background, daemon=True,
                     name="model-load").start()


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    with open(INDEX_PATH, "r", encoding="utf-8") as fh:
        return HTMLResponse(fh.read())


@app.get("/api/boot")
async def api_boot() -> JSONResponse:
    """首屏轮询：加载状态 + 看板数据。未就绪时前端显示进度而不是空白。"""
    st = core.status()
    body = {"status": st, "dashboard": None}
    if st["stage"] == "ready":
        body["dashboard"] = core.dashboard()
    return JSONResponse(body)


@app.get("/api/ping")
async def api_ping() -> JSONResponse:
    import time as _t
    LAST_SEEN["t"] = _t.time()
    return JSONResponse({"ok": True})


@app.get("/api/dashboard")
async def api_dashboard() -> JSONResponse:
    return JSONResponse(core.dashboard())


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/ask")
async def api_ask(payload: dict):
    query = (payload.get("query") or "").strip()
    k = int(payload.get("k") or core.DEFAULT_K)
    mode = payload.get("mode") or "hybrid"
    if not query:
        return JSONResponse({"error": "query 不能为空"}, status_code=400)

    if core.status()["stage"] != "ready":
        return JSONResponse({"error": "模型加载中"}, status_code=503,
                            headers={"Retry-After": "3"})

    async def event_stream():
        loop = asyncio.get_running_loop()
        try:
            res = await loop.run_in_executor(
                GPU_POOL, lambda: core.retrieve_only(query, k, mode))
        except Exception as exc:                              # noqa: BLE001
            yield _sse("done", {"status": "llm_error",
                                "error": f"检索失败: {exc}"})
            return

        hits = [{kk: h[kk] for kk in
                 ("chunk_id", "title_path", "url", "section", "text", "rrf_score")}
                for h in res["hits"]]
        for h in hits:
            h["text"] = h["text"][:400]
        yield _sse("citations", {
            "hits": hits, "top_dense": res["top_dense"],
            "retrieve_ms": res["retrieve_ms"],
        })

        if res["gate"] != "pass":
            yield _sse("done", {
                "status": "refused", "reason": res["gate"],
                "answer": res["message"], "citations": [],
                "timing": {"retrieve_ms": res["retrieve_ms"]},
            })
            return

        queue: asyncio.Queue = asyncio.Queue()

        def worker() -> None:
            parts: list[str] = []
            try:
                for piece in core.stream_generate(query, res["hits"]):
                    parts.append(piece)
                    loop.call_soon_threadsafe(queue.put_nowait, ("token", piece))
                loop.call_soon_threadsafe(queue.put_nowait, ("end", "".join(parts)))
            except Exception as exc:                          # noqa: BLE001
                loop.call_soon_threadsafe(queue.put_nowait, ("err", str(exc)))

        threading.Thread(target=worker, daemon=True, name="llm-stream").start()

        while True:
            kind, value = await queue.get()
            if kind == "token":
                yield _sse("token", {"t": value})
            elif kind == "end":
                fin = core.finalize(value, res["hits"])
                yield _sse("done", {
                    "status": fin["status"],
                    "answer": value,
                    "citations": fin["citations"],
                    "refused": fin["refused"],
                    "partial": fin["partial"],
                    "timing": {"retrieve_ms": res["retrieve_ms"]},
                })
                return
            else:
                yield _sse("done", {"status": "llm_error", "error": value})
                return

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache",
                 "X-Accel-Buffering": "no",
                 "Connection": "keep-alive"},
    )


def serve(port: int = 0, host: str = "127.0.0.1"):
    """给 desktop.py 调用：返回 (server, thread, 实际端口)。"""
    import uvicorn

    config = uvicorn.Config(app, host=host, port=port, log_level="warning",
                            workers=1, reload=False)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=False, name="uvicorn")
    thread.start()

    import time
    for _ in range(200):
        if getattr(server, "servers", None):
            sock = server.servers[0].sockets[0]
            return server, thread, sock.getsockname()[1]
        time.sleep(0.05)
    raise RuntimeError("uvicorn 未能启动")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8765"))
    print(f"打开 http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
