"""环境自检：确认依赖、模板、DouZero 权重都在，识别层能加载。

    python 自检.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def imread_any(path: Path) -> np.ndarray | None:
    import cv2

    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    print("=" * 46)
    print(" 斗地主军师 · 环境自检")
    print("=" * 46)
    ok = True

    # 1. 依赖
    for mod in ("numpy", "cv2", "tkinter"):
        try:
            m = __import__(mod)
            print(f"  [OK]   {mod} {getattr(m, '__version__', '')}")
        except Exception as exc:  # noqa: BLE001
            print(f"  [缺失] {mod}: {exc}")
            ok = False
    try:
        import torch

        print(f"  [OK]   torch {torch.__version__}")
    except Exception as exc:  # noqa: BLE001
        print(f"  [缺失] torch: {exc}  → 决策引擎会不可用")
        ok = False
    if not ok:
        return 1

    # 2. 模板
    from ddzcore.vision import DIG_DIR, TPL_DIR

    tpl = sorted(TPL_DIR.glob("*.png")) if TPL_DIR.exists() else []
    dig = sorted(DIG_DIR.glob("*.png")) if DIG_DIR.exists() else []
    print(f"  [{'OK' if tpl else '缺失'}]   模板 {len(tpl)} 张   {TPL_DIR}")
    print(f"  [{'OK' if dig else '缺失'}]   记牌器数字 {len(dig)} 个")
    if not tpl:
        ok = False

    # 3. DouZero
    from ddzcore.paths import douzero_root

    ck = douzero_root() / "baselines" / "douzero_WP"
    missing = [f"{p}.ckpt" for p in ("landlord", "landlord_up", "landlord_down")
               if not (ck / f"{p}.ckpt").exists()]
    print(f"  [{'OK' if not missing else '缺失'}]   DouZero 权重   {ck}")
    if missing:
        print(f"         缺 {missing}")
        ok = False

    # 4. 识别层
    try:
        from ddzcore.vision import Screen

        s = Screen()
        print(f"  [OK]   识别层加载成功（模板 {len(s.samples)} 张 / 数字 {len(s.digits)} 个）")
    except Exception as exc:  # noqa: BLE001
        print(f"  [失败] 识别层: {exc}")
        return 1

    # 5. 决策层
    try:
        from ddzcore.douzero_backend import DouZeroAdvisor, available

        if available():
            DouZeroAdvisor()
            print("  [OK]   DouZero 初始化成功")
        else:
            print("  [缺失] DouZero 权重不可用，界面会显示「无引擎」")
            ok = False
    except Exception as exc:  # noqa: BLE001
        print(f"  [失败] DouZero: {type(exc).__name__}: {exc}")
        ok = False

    # 6. 拿一张现成截图试跑
    for p in sorted((ROOT / "tests" / "fixtures").glob("*.png")):
        img = imread_any(p)
        if img is None:
            continue
        import cv2

        if img.shape[:2] != (810, 1440):
            img = cv2.resize(img, (1440, 810), interpolation=cv2.INTER_AREA)
        from ddzcore.cards import fmt

        hand = s.read_hand(img)
        print(f"  [试跑] {p.name:20} {len(hand):2} 张  {fmt(hand)}")

    print()
    if ok:
        print("自检通过。双击 启动.bat，或运行 python hud.py")
        return 0
    print("有问题，看上面的 [缺失]/[失败] 项。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
