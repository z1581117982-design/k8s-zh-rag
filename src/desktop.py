#!/usr/bin/env python3
"""桌面启动器：三级降级，保证总能打开一个像样的窗口。

为什么要三级：
  pywebview 依赖 pythonnet + .NET 运行时，在 `pip install --target` 这种
  非标准安装下经常解析不到 Python.Runtime.Loader（本机实测如此）。
  为它调环境不值当——我们要的是"一个没有地址栏的窗口"，不是某个具体库。

降级链：
  1. pywebview         原生窗口，最像桌面应用
  2. Edge/Chrome --app 独立无边框窗口（无标签页/地址栏），进程退出即关服务
  3. 默认浏览器         最后的兜底，保证能看见界面

用法：
  python src/desktop.py            # 自动降级
  python src/desktop.py --browser  # 直接走 Edge --app
  python src/desktop.py --server   # 只起服务，自己开浏览器
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app as webapp          # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TITLE = "Kubernetes 中文文档 · RAG 问答"


def find_browser() -> str | None:
    """按优先级找一个 Chromium 系浏览器。"""
    cands = [
        os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
    ]
    for path in cands:
        if os.path.exists(path):
            return path
    return None


def run_app_window(url: str) -> None:
    """用 Edge/Chrome 的 --app 模式开独立窗口。

    注意：**不要等启动器进程**。msedge.exe 会把真正的浏览器进程 fork 出去然后
    自己立刻退出，等它就会误判为"窗口已关闭"。窗口生命周期靠前端心跳判断。
    """
    exe = find_browser()
    if not exe:
        raise RuntimeError("没有找到 Edge/Chrome")

    # 单独的 user-data-dir：否则会并进用户已有的浏览器会话，失去"独立应用"观感
    profile = os.path.join(ROOT, ".cache", "appwindow")
    os.makedirs(profile, exist_ok=True)
    cmd = [
        exe,
        f"--app={url}",
        f"--user-data-dir={profile}",
        "--window-size=1240,860",
        "--no-first-run",
        "--no-default-browser-check",
    ]
    print(f"[desktop] 用 {os.path.basename(exe)} --app 打开窗口", flush=True)
    subprocess.Popen(cmd, close_fds=True)


def wait_for_window(grace: int = 60, idle: int = 25) -> str:
    """等到窗口关闭或判定失败。

    返回 "closed"（窗口正常开关过一次后关闭）/ "no_window"（一直没连上）
    """
    import time
    started = time.time()
    while True:
        time.sleep(2)
        last = webapp.LAST_SEEN["t"]
        if last <= 0:
            if time.time() - started > grace:
                return "no_window"
            continue
        if time.time() - last > idle:
            return "closed"


def run_webview(url: str) -> bool:
    """尝试 pywebview；成功返回 True，失败返回 False（交给下一级）。"""
    # 先探一下 pythonnet：它挂了的话 webview.start 会抛一大段栈，
    # 对着控制台演示很难看，这里提前短路。
    try:
        import clr  # noqa: F401
    except Exception as exc:                      # noqa: BLE001
        print(f"[desktop] pythonnet 不可用（{type(exc).__name__}），跳过 pywebview",
              file=sys.stderr)
        return False

    try:
        import webview
    except ImportError:
        print("[desktop] 未安装 pywebview，降级到浏览器窗口", file=sys.stderr)
        return False

    try:
        window = webview.create_window(TITLE, url, width=1240, height=860,
                                       min_size=(980, 640),
                                       background_color="#0f1115")
        webview.start(window)
        return True
    except Exception as exc:                       # noqa: BLE001
        print(f"[desktop] pywebview 不可用（{type(exc).__name__}: {exc}）",
              file=sys.stderr)
        print("[desktop] 自动降级到 Edge/Chrome --app 窗口", file=sys.stderr)
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--browser", action="store_true", help="跳过 pywebview")
    ap.add_argument("--server", action="store_true", help="只起服务，不自动开窗")
    args = ap.parse_args()

    print("[desktop] 启动本地服务…", flush=True)
    server, thread, port = webapp.serve(port=0)
    url = f"http://127.0.0.1:{port}"
    print(f"[desktop] {url}", flush=True)

    try:
        if args.server:
            print("[desktop] 自己打开上面的地址；Ctrl+C 结束", flush=True)
            thread.join()
        elif args.browser or not run_webview(url):
            try:
                run_app_window(url)
            except Exception as exc:               # noqa: BLE001
                print(f"[desktop] 无法启动浏览器（{exc}）", file=sys.stderr)
            state = wait_for_window()
            if state == "no_window":
                # --app 被环境拦掉时（没有交互桌面/被策略禁用），退到默认浏览器，
                # 保证用户至少能看到界面
                print("[desktop] 独立窗口没有起来，改用默认浏览器打开", flush=True)
                import webbrowser
                webbrowser.open(url)
                thread.join()
            else:
                print("[desktop] 窗口已关闭", flush=True)
        else:
            print("[desktop] 窗口已关闭", flush=True)
    except KeyboardInterrupt:
        print("\n[desktop] 收到中断", flush=True)
    finally:
        print("[desktop] 正在关闭服务…", flush=True)
        try:
            server.should_exit = True
            thread.join(timeout=5)
            import torch
            torch.cuda.empty_cache()
        except Exception:                          # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
