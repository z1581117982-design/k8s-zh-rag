"""API key 加载：从仓库根目录的 apikey.txt 读取，支持**热更新**。

设计目标：改完 apikey.txt 不需要重启进程，下一次调用就生效。
做法是每次 load 都 stat 一次文件，mtime 变了才重新读——代价是一次系统调用，
比「启动时读一次」多出来的成本可以忽略，换来的是不用重启。

支持三种写法的 key 文件（用户随时可能换格式）：
  1. 单行裸 key：            sk-xxxxxxxx
  2. 键值对：                DEEPSEEK_API_KEY=sk-xxxxxxxx
  3. 单行 JSON：             {"deepseek_api_key": "sk-xxxxxxxx"}

优先级：环境变量 > key 文件。CI/临时覆盖用环境变量，日常用文件。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(ROOT, "apikey.txt")
DEFAULT_ENV = "DEEPSEEK_API_KEY"

# mtime 缓存：文件没变就不重复解析
_cache: dict[str, object] = {"path": None, "mtime": -1.0, "key": None}


def parse_key_text(raw: str) -> str | None:
    text = raw.strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return None
        for field in ("deepseek_api_key", "api_key", "key", "token"):
            if isinstance(obj.get(field), str) and obj[field].strip():
                return obj[field].strip()
        return None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            _, _, value = line.partition("=")
            return value.strip().strip("'\"") or None
        return line
    return None


def load_api_key(path: str = DEFAULT_PATH, env: str = DEFAULT_ENV,
                 required: bool = True) -> str | None:
    """返回可用的 API key。文件被改动后自动重新读取。"""
    from_env = os.environ.get(env, "").strip()
    if from_env:
        return from_env

    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(
                f"找不到 key 文件：{path}\n"
                f"请在其中写入一行 sk-... 的 key，或设置环境变量 {env}"
            )
        return None

    mtime = os.stat(path).st_mtime
    if _cache["path"] != path or _cache["mtime"] != mtime:
        with open(path, "r", encoding="utf-8-sig") as fh:
            _cache["key"] = parse_key_text(fh.read())
        _cache["path"] = path
        _cache["mtime"] = mtime
        print(f"[keys] 已加载 {os.path.basename(path)}（{mtime:.0f}）", file=sys.stderr)

    key = _cache["key"]
    if required and not key:
        raise ValueError(f"{path} 中没有解析出有效 key")
    return key  # type: ignore[return-value]


def mask(key: str | None) -> str:
    """日志里显示用，绝不打印完整 key。"""
    if not key:
        return "<none>"
    return f"{key[:5]}...{key[-2:]} (len={len(key)})"


if __name__ == "__main__":
    k = load_api_key(required=False)
    print("key:", mask(k))
