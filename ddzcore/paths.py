"""资源路径解析：开发时用项目目录，打包成 exe 后用解压出来的临时目录。

两个不同的概念，不能混：

  bundle_root()  只读资源（assets 模板、DouZero 权重）—— 打包后在 sys._MEIPASS 里
  app_root()     可写目录（logs、配置）—— 永远在 exe 旁边，不能写进 _MEIPASS

混用的话，打包后会往只读的临时目录里写日志，直接报错。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def bundle_root() -> Path:
    """只读资源根目录。"""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[1]


def app_root() -> Path:
    """可写根目录（日志、配置）。打包后是 exe 所在目录。"""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def assets_dir() -> Path:
    return bundle_root() / "assets"


def douzero_root() -> Path:
    """DouZero 源码根（含 baselines/douzero_WP/*.ckpt）。

    查找顺序：
      1. 环境变量 DDZ_DOUZERO_ROOT
      2. 项目内的 douzero_src/（仓库自带，含权重的 17 MB）
      3. 打包后的 _internal/douzero_src
    """
    env = os.environ.get("DDZ_DOUZERO_ROOT")
    if env:
        return Path(env)
    for cand in (Path(__file__).resolve().parents[1] / "douzero_src", bundle_root() / "douzero_src"):
        if (cand / "baselines").exists():
            return cand
    return bundle_root() / "douzero_src"


def logs_dir() -> Path:
    p = app_root() / "logs"
    p.mkdir(parents=True, exist_ok=True)
    return p
