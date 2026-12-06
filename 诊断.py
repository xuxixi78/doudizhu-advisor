"""现场诊断：抓当前一帧，把识别链路的真实数据逐项打出来。

识别不准、手牌不对、建议奇怪时先跑这个：

    python 诊断.py

会把当前画面存到 logs\\diag_live.png，并打印窗口尺寸、手牌、桌面、记牌器、
地主标记、轮次判定。不改任何东西，可以放心跑。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from ddzcore.cards import RANK_NAMES, fmt  # noqa: E402


def save_png(img: np.ndarray, path: Path) -> bool:
    """中文路径安全写入（cv2.imwrite 对非 ASCII 路径会静默失败）。"""
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(str(path))
    return bool(ok)


def main() -> int:
    from ddzcore.vision import BASE_H, BASE_W, PLAY_BTN_BOX, Screen

    print("=" * 52)
    print(" 现场诊断")
    print("=" * 52)

    screen = Screen()
    try:
        img = screen.grab()
    except Exception as exc:  # noqa: BLE001
        print(f"[失败] 抓不到游戏窗口：{exc}")
        print("       先把欢乐斗地主打开、停在牌桌上再跑。")
        return 1

    h, w = img.shape[:2]
    print(f"\n[窗口] 客户区 {screen.client_size[0]}x{screen.client_size[1]}  "
          f"归一化后 {w}x{h}")
    if img.mean() < 5:
        print("       ⚠ 画面全黑：窗口被最小化了，PrintWindow 拿不到内容")
        return 1

    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    shot = logs / "diag_live.png"
    if save_png(img, shot):
        print(f"[截图] {shot}")

    # 手牌
    hand = screen.read_hand(img)
    print(f"\n[手牌] {len(hand)} 张: {fmt(hand)}")
    from collections import Counter

    cnt = Counter(hand)
    bombs = [RANK_NAMES[r] for r, n in cnt.items() if n == 4]
    if bombs:
        print(f"       其中炸弹: {' '.join(bombs)}")
    if len(hand) not in (0, 17, 20):
        print(f"       ⚠ 张数异常（正常是 0 / 17 / 20），可能窗口比例不对或换皮肤了")

    # 桌面
    for who in ("上家", "下家", "我"):
        t = screen.read_table(img, who)
        print(f"[桌面] {who}: {len(t)} 张 {fmt(t) if t else '-'}")

    # 记牌器
    counter = screen.read_counter(img)
    live = {RANK_NAMES[r]: v for r, v in counter.items() if v}
    print(f"\n[记牌器] counter_ok={screen.counter_ok}  读到 {len(live)} 格")
    if live:
        print(f"         {live}")
    else:
        print("         一格都没读到 —— 游戏内记牌器没开（付费道具），或被弹窗压住")

    # 状态判断
    print(f"\n[状态] 地主标记={screen.read_landlord(img)}  "
          f"底牌翻开={screen.bottom_shown(img)}  结算页={screen.result_screen(img)}")

    x, y, bw, bh = PLAY_BTN_BOX
    roi = img[y:y + bh, x:x + bw]
    if roi.size:
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (10, 110, 140), (32, 255, 255))
        ratio = float(mask.mean() / 255)
        print(f"       轮次判定区 ({x},{y},{bw},{bh}) 橙色占比 {ratio:.3f} "
              f"→ my_turn={ratio > 0.25}")
        if save_png(roi, logs / "diag_btn.png"):
            print(f"       判定区截图 {logs / 'diag_btn.png'}")

    print("\n把上面的输出复制给我。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
