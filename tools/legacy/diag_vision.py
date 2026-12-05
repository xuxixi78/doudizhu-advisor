"""离线诊断：拿真实牌局截图跑一遍识别，看哪一步退化了。

    python tools\diag_vision.py <截图> [<截图> ...]
    python tools\diag_vision.py --all      # 扫描 doudizhu-ai\logs 里的历史牌局图
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ddzcore.cards import fmt                       # noqa: E402
from ddzcore.vision import (CARDS, HAND_BOX, Screen, TABLE_BOXES)  # noqa: E402

OLD_LOGS = Path(r"E:\游戏开发\doudizhu-ai\logs")


def load(p: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def hit_detail(screen: Screen, img: np.ndarray, box=HAND_BOX, prefix="m", thr=0.55):
    """逐模板报最高分和位置，用来看清是「没命中」还是「命中错位」。"""
    x, y, w, h = box
    roi = img[y:y + h, x:x + w]
    rows = []
    for name, tpl in screen.samples.items():
        if not name.startswith(prefix):
            continue
        card = name[1:]
        if card not in CARDS:
            continue
        th, tw = tpl.shape[:2]
        if th > roi.shape[0] or tw > roi.shape[1]:
            rows.append((name, -1.0, -1, -1, "模板比 ROI 大"))
            continue
        res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, mxloc = cv2.minMaxLoc(res)
        cnt = int((res >= thr).sum())
        rows.append((name, float(mx), int(mxloc[0] + x), int(mxloc[1] + y), f"≥{thr}: {cnt} 点"))
    return rows


def report(path: Path) -> None:
    img = load(path)
    screen = Screen(image=img)
    hand = screen.read_hand(img)
    counter = screen.read_counter(img)
    landlord = screen.read_landlord(img)
    bottom = screen.bottom_shown(img)
    my_turn = screen.my_turn(img)
    table = {k: screen.read_table(img, k) for k in TABLE_BOXES}

    print(f"\n=== {path.name} ===")
    print(f"手牌 {len(hand):2d} 张: {fmt(hand)}")
    print(f"记牌器: {counter}")
    print(f"地主: {landlord}   底牌翻开: {bottom}   轮到我: {my_turn}")
    print(f"桌面: { {k: fmt(v) for k, v in table.items()} }")
    if not hand:
        print("-- 手牌区逐模板最高分（排前 8）--")
        rows = sorted(hit_detail(screen, img), key=lambda r: -r[1])[:8]
        for name, score, px, py, note in rows:
            print(f"   {name:6} {score:.3f} @({px},{py})  {note}")
    else:
        # 手牌识别出来了：把每个命中的 x 分布打出来，看间距
        x, y, w, h = HAND_BOX
        roi = img[y:y + h, x:x + w]
        peaks = []
        for name, tpl in screen.samples.items():
            if not name.startswith("m") or name[1:] not in CARDS:
                continue
            res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= 0.75)
            if len(xs):
                peaks.append((int(xs.min() + x), int(xs.max() + x), name, round(float(res.max()), 3)))
        peaks.sort()
        print("-- 各模板强命中(≥0.75)的 x 区间 --")
        for lo, hi, name, sc in peaks:
            print(f"   {name:6} x={lo:4d}..{hi:4d}  max={sc}")


def main() -> int:
    args = sys.argv[1:]
    if args == ["--all"]:
        files = sorted(OLD_LOGS.glob("*.png"))
    elif args:
        files = [Path(a) for a in args]
    else:
        print(__doc__)
        return 1
    for f in files:
        try:
            report(f)
        except Exception as exc:  # noqa: BLE001
            print(f"{f.name}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
