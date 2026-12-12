#!/usr/bin/env python3
"""按 HF 文件列表直接下载模型，绕开 huggingface_hub 的 HEAD 探测。

为什么需要这个：hf-mirror 对 `/api/models/.../revision/main` 的 HEAD 请求不返回
hub 期望的响应头，huggingface_hub 0.24 会判成"连不上"，而同一个域名用 requests
直接 GET 是 200。所以这里自己列文件、自己下载，再用本地目录加载。

用法：
  python bench/fetch_model.py BAAI/bge-reranker-v2-m3
  python bench/fetch_model.py BAAI/bge-reranker-v2-m3 --dest .cache/models/bge-reranker-v2-m3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import requests

ENDPOINTS = ["https://hf-mirror.com", "https://huggingface.co"]
SKIP_SUFFIX = (".gitattributes", ".md", ".msgpack", ".h5", ".ot", ".bin")


def api_files(repo: str, endpoint: str) -> list[str]:
    r = requests.get(f"{endpoint}/api/models/{repo}", timeout=20)
    r.raise_for_status()
    data = r.json()
    names = []
    for s in data.get("siblings", []):
        name = s.get("rfilename") or ""
        if not name or name.startswith("."):
            continue
        if name.endswith(SKIP_SUFFIX):
            continue
        names.append(name)
    return names


def download(repo: str, dest: str, endpoint: str, files: list[str]) -> None:
    os.makedirs(dest, exist_ok=True)
    for i, name in enumerate(files, 1):
        target = os.path.join(dest, name.replace("/", os.sep))
        os.makedirs(os.path.dirname(target) or dest, exist_ok=True)
        if os.path.exists(target) and os.path.getsize(target) > 0:
            print(f"  [{i}/{len(files)}] skip {name} ({os.path.getsize(target)/1e6:.1f} MB)")
            continue
        url = f"{endpoint}/{repo}/resolve/main/{name}"
        t0 = time.time()
        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            got = 0
            tmp = target + ".part"
            with open(tmp, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if chunk:
                        fh.write(chunk)
                        got += len(chunk)
                        if total and got % (200 << 20) < (1 << 20):
                            pct = got / total * 100
                            print(f"    {name}: {pct:.0f}% "
                                  f"({got/1e6:.0f}/{total/1e6:.0f} MB)")
            os.replace(tmp, target)
        dt = time.time() - t0
        print(f"  [{i}/{len(files)}] ok {name} "
              f"{os.path.getsize(target)/1e6:.1f} MB in {dt:.0f}s")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--dest", default=None)
    ap.add_argument("--endpoint", default=None)
    args = ap.parse_args()

    dest = args.dest or os.path.join(
        ".cache", "models", args.repo.split("/")[-1])

    endpoints = [args.endpoint] if args.endpoint else ENDPOINTS
    last_err = None
    for ep in endpoints:
        try:
            print(f"[fetch] 尝试 {ep} …")
            files = api_files(args.repo, ep)
            if not files:
                raise RuntimeError("文件列表为空")
            print(f"[fetch] {len(files)} 个文件 -> {dest}")
            for f in files:
                print(f"       {f}")
            download(args.repo, dest, ep, files)
            print(f"[fetch] 完成 -> {os.path.abspath(dest)}")
            return 0
        except Exception as exc:                     # noqa: BLE001
            last_err = exc
            print(f"[fetch] {ep} 失败：{type(exc).__name__}: {exc}")
    print(f"[fetch] 全部失败：{last_err}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
