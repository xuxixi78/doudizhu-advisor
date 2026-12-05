"""打包后的程序入口。

两件事：
  1. 启动前做一次环境自检，把结果写进「运行日志.txt」——
     打包版没有控制台，DouZero 到底加载上没有，只能靠这个文件看；
  2. 启动悬浮条。任何异常都写进「启动错误.log」，不会静默消失。
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path


def _base() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _self_check() -> str:
    """把关键依赖和引擎状态写下来，出问题时一眼定位。"""
    lines: list[str] = []
    lines.append(f"frozen={getattr(sys, 'frozen', False)}")
    lines.append(f"base={_base()}")
    try:
        from ddzcore.paths import assets_dir, bundle_root, douzero_root

        lines.append(f"bundle_root={bundle_root()}")
        lines.append(f"assets={assets_dir()}  存在={assets_dir().exists()}")
        lines.append(f"douzero_root={douzero_root()}  存在={douzero_root().exists()}")
    except Exception as exc:  # noqa: BLE001
        lines.append(f"paths FAIL {type(exc).__name__}: {exc}")

    for mod in ("numpy", "cv2", "torch", "tkinter"):
        try:
            m = __import__(mod)
            lines.append(f"{mod} {getattr(m, '__version__', 'ok')}")
        except Exception as exc:  # noqa: BLE001
            lines.append(f"{mod} FAIL {type(exc).__name__}: {exc}")

    try:
        from ddzcore.vision import Screen

        s = Screen()
        lines.append(f"模板识别 加载 {len(s.samples)} 张牌 / {len(s.digits)} 个数字")
    except Exception as exc:  # noqa: BLE001
        lines.append(f"模板识别 FAIL {type(exc).__name__}: {exc}")

    try:
        from ddzcore.douzero_backend import DouZeroAdvisor, available

        ok = available()
        lines.append(f"DouZero 权重可用={ok}")
        if ok:
            DouZeroAdvisor()
            lines.append("DouZero 初始化成功 ✅")
        else:
            lines.append("DouZero 权重缺失 ❌ 只会显示「无引擎」")
    except Exception as exc:  # noqa: BLE001
        lines.append(f"DouZero FAIL {type(exc).__name__}: {exc}")
    return "\n".join(lines)


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    base = _base()
    try:
        (base / "运行日志.txt").write_text(_self_check(), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

    try:
        from hud import Hud

        Hud().run()
        return 0
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()
        try:
            (base / "启动错误.log").write_text(tb, encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
        print(tb, file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
