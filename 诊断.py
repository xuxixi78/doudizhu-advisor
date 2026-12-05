"""现场诊断：抓当前这一帧，把识别链路每一环的真实数据打出来。

识别不准、一直显示"等对手"、建议离谱时先跑这个：

    python 诊断.py

会把当前画面存到 logs\diag_live.png，并打印：
  窗口尺寸 / 检测到的每张牌 / 区域划分 / 手牌 / 桌面 / 记牌器 / 轮次判定
"""
from __future__ import annotations

import ctypes
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from ddzcore.cards import RANK_NAMES, fmt  # noqa: E402


def main() -> int:
    from ddzcore.yolo_vision import YoloScreen
    from ddzcore.vision import PLAY_BTN_BOX

    print("=" * 52)
    print(" 现场诊断")
    print("=" * 52)

    screen = YoloScreen()
    try:
        img = screen.grab()
    except Exception as exc:  # noqa: BLE001
        print(f"[失败] 抓不到游戏窗口：{exc}")
        print("       先把欢乐斗地主打开，停在牌桌上再跑。")
        return 1

    h, w = img.shape[:2]
    print(f"\n[窗口] 客户区 {w}x{h}   亮度均值 {img.mean():.1f}")
    if img.mean() < 5:
        print("       ⚠ 画面全黑：窗口被最小化，PrintWindow 拿不到内容")
        return 1

    # 保存原图（中文路径要用 imencode）
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    shot = logs / "diag_live.png"
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(str(shot))
        print(f"[截图] {shot}")

    # ---- 检测 ----
    dets = screen.detect(img)
    print(f"\n[检测] scale={screen.cal.scale:.3f}   共 {len(dets)} 个目标")
    for d in dets:
        print(f"    x={d.x0:6.0f} y={d.y0:5.0f}  {d.name:6} {d.conf:.2f}  中心({d.cx:.0f},{d.cy:.0f})")

    print(f"\n[区域] {screen.last_zones}")

    hand = screen.read_hand(img)
    print(f"\n[手牌] {len(hand)} 张: {fmt(hand)}")
    cnt = Counter(hand)
    bombs = [RANK_NAMES[r] for r, n in cnt.items() if n == 4]
    if bombs:
        print(f"       其中炸弹: {' '.join(bombs)}")
    for who in ("上家", "下家", "我"):
        t = screen.read_table(img, who)
        print(f"[桌面] {who}: {len(t)} 张 {fmt(t) if t else '-'}")

    # ---- 轮次判定（关键）----
    base = screen._to_base(img)
    x, y, bw, bh = PLAY_BTN_BOX
    roi = base[y:y + bh, x:x + bw]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (10, 110, 140), (32, 255, 255))
    ratio = float(mask.mean() / 255)
    print(f"\n[轮次] 判定区 PLAY_BTN_BOX=({x},{y},{bw},{bh}) 在 {screen._to_base(img).shape[1]}x"
          f"{screen._to_base(img).shape[0]} 上")
    print(f"       橙色占比 {ratio:.3f}   阈值 0.25   ->  my_turn={ratio > 0.25}")
    ok, b2 = cv2.imencode(".png", roi)
    if ok:
        b2.tofile(str(logs / "diag_btn.png"))
        print(f"       判定区截图 {logs / 'diag_btn.png'}")
    # 整条底部按钮带的橙色分布，帮助判断按钮实际在哪
    print("\n[底部橙色分布] 每 60px 一段（占比>0.25 说明这段有亮色按钮）")
    band_y = 470
    for bx in range(0, base.shape[1] - 60, 60):
        seg = base[band_y:band_y + 80, bx:bx + 60]
        if seg.size == 0:
            continue
        s_hsv = cv2.cvtColor(seg, cv2.COLOR_BGR2HSV)
        s_mask = cv2.inRange(s_hsv, (10, 110, 140), (32, 255, 255))
        r = float(s_mask.mean() / 255)
        if r > 0.08:
            print(f"    x={bx:4}-{bx+60:4}  {r:.2f}  {'← 可能是出牌按钮' if r > 0.25 else ''}")

    counter = screen.read_counter(img)
    live = {RANK_NAMES[r]: v for r, v in counter.items() if v}
    print(f"\n[记牌器] counter_ok={screen.counter_ok}  读到 {len(live)} 格: {live}")

    print(f"\n[地主标记] {screen.read_landlord(img)}    底牌翻开={screen.bottom_shown(img)}")
    print("\n把上面的输出复制给我。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
