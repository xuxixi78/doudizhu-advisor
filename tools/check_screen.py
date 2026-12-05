"""读一次屏幕，把截图和识别结果都打出来，用来确认读屏在这台机器上通不通。

    python tools\\check_screen.py

截图存到 logs/check.png，识别结果打印出来。对着游戏看一眼就知道准不准。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ddzcore.auto import AutoCoach          # noqa: E402
from ddzcore.cards import RANK_NAMES, fmt   # noqa: E402
from ddzcore.vision import Screen           # noqa: E402


def main() -> int:
    try:
        screen = Screen()
        img = screen.grab()
    except Exception as exc:  # noqa: BLE001
        print(f"[x] 截图失败：{exc}")
        return 1

    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(logs / "check.png"))
    print(f"截图 {img.shape[1]}x{img.shape[0]} 平均亮度 {img.mean():.1f} → logs/check.png")
    if img.mean() < 12:
        print("[x] 截图基本是黑的：游戏可能最小化了，或者这个窗口不接受后台截图")
        return 1

    coach = AutoCoach(screen)
    snap = coach.snapshot_from(img)
    print(f"手牌 {len(snap.hand)} 张: {fmt(snap.hand)}")
    print("记牌器: " + " ".join(f"{RANK_NAMES[r]}×{n}" for r, n in sorted(snap.counter.items(), reverse=True)))
    print("地主标记:", {None: "未识别", 0: "我", 1: "下家", 2: "上家"}[snap.landlord])
    print("轮到我:", snap.my_turn)
    for who in ("上家", "下家", "我"):
        cards = snap.table.get(who) or []
        print(f"  {who} 桌上: {fmt(cards) if cards else '—'}")

    total = len(snap.hand) + sum(snap.counter.values())
    print(f"\n总数校验: {len(snap.hand)} + {sum(snap.counter.values())} = {total}"
          f"（54 减去已出的牌，正常应该在 40~54 之间）")
    if not snap.hand:
        print("[x] 没读到手牌。可能的情况：")
        print("    1. 当前不在牌桌上（结算页 / 大厅 / 叫地主前）——正常，等发完牌再读")
        print("    2. 窗口大小被改过——坐标按客户区 1440x810 标定，恢复默认大小")
        print("    3. 换了皮肤——模板要重抓")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
