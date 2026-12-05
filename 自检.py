"""安装自检：确认识别层在这个项目里能正常工作。

    python 自检.py

跑一张项目自带的截图，打印识别结果。全部正常说明环境没问题。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def imread_any(path: Path) -> np.ndarray | None:
    """中文路径安全读取。"""
    import cv2

    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    except Exception:  # noqa: BLE001
        return cv2.imread(str(path))


def main() -> int:
    print("=" * 46)
    print(" 斗地主军师 · YOLO 版 自检")
    print("=" * 46)

    ok = True

    # 1. 依赖
    for mod in ("torch", "torchvision", "ultralytics", "cv2", "tkinter"):
        try:
            __import__(mod)
            print(f"  [OK]   {mod}")
        except Exception as exc:  # noqa: BLE001
            print(f"  [缺失] {mod}: {exc}")
            ok = False
    if not ok:
        print("\n依赖不全，先运行 启动YOLO.bat 让它自动安装。")
        return 1

    # 2. 权重
    w = ROOT / "assets" / "yolo" / "best.pt"
    print(f"  [{'OK' if w.exists() else '缺失'}]   识别模型 {w.name} "
          f"({w.stat().st_size / 1e6:.1f} MB)" if w.exists() else f"  [缺失] 识别模型 {w}")
    if not w.exists():
        return 1

    # 3. 识别层
    from ddzcore.cards import fmt
    from ddzcore.yolo_vision import YoloScreen

    screen = YoloScreen()
    print("  [OK]   识别层加载成功")

    # 4. 拿一张项目里现成的截图试跑
    samples = list((ROOT / "logs").glob("*.png"))
    if not samples:
        print("\n  (logs 里没有截图，跳过识别实测；打开游戏后直接看悬浮条即可)")
        return 0
    for p in samples[:3]:
        img = imread_any(p)
        if img is None or img.shape[0] < 400:
            continue
        hand = screen.read_hand(img)
        print(f"  [试跑] {p.name:16} {img.shape[1]}x{img.shape[0]}  ->  "
              f"{len(hand)} 张 {fmt(hand)}")

    print("\n自检通过。直接双击「启动YOLO.bat」，或运行 python hud_yolo.py。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
