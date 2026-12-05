"""现场诊断：一句话说清「现在这一帧到底哪里没认出来」。

    python tools\doctor.py                # 抓当前游戏窗口
    python tools\doctor.py 某张截图.png    # 回放已经存下来的图

输出每一项的实测值 + 置信度 + 人话结论，并把关键区域放大存到 logs\doctor\，
看不清就打开那几张图对照。改识别参数前后都先跑它。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ddzcore.auto import AutoCoach, Snapshot          # noqa: E402
from ddzcore.cards import RANK_NAMES, fmt             # noqa: E402
from ddzcore.vision import (BOTTOM_BOX, COUNTER_ROW, HAND_BOX,   # noqa: E402
                            PLAY_BTN_BOX, Screen)

OUT = ROOT / "logs" / "doctor"


def load(path: str) -> np.ndarray:
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def zoom(img: np.ndarray, box, k: int, name: str) -> None:
    x, y, w, h = box
    roi = img[y:y + h, x:x + w]
    if roi.size == 0:
        return
    big = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    cv2.imencode(".png", big)[1].tofile(str(OUT / f"{name}.png"))


def verdicts(snap: Snapshot, screen: Screen) -> list[str]:
    """把实测值翻成人话，按「能不能用」排序。"""
    out: list[str] = []
    n = len(snap.hand)
    if snap.dark:
        out.append("✗ 截图全黑：游戏窗口被最小化了。还原窗口就行，PrintWindow 抓不到最小化的画面。")
        return out
    if n == 0:
        out.append("✗ 手牌区什么都没读到：不在牌桌上（大厅/结算页/叫地主前），"
                   "或者窗口尺寸和标定差太多。")
    elif n in (17, 20):
        out.append(f"✓ 手牌读全了 {n} 张：{fmt(snap.hand)}")
    else:
        out.append(f"? 手牌读到 {n} 张：{fmt(snap.hand)}（打牌中本来就可能是任意张，"
                   f"对照游戏画面点一遍确认）")
    if snap.counter_ok:
        total = sum(snap.counter.values())
        out.append(f"✓ 记牌器读到 15 格，外面共 {total} 张")
    else:
        out.append("✗ 记牌器没读到：要么没开「记牌器」道具，要么被商店/任务弹窗压住了。"
                   "这时「外面剩什么」没有数据源，只能按手牌给建议。")
    if snap.landlord is None:
        out.append("· 地主标记没认出来（叫牌阶段正常；打牌阶段还认不出就看下一帧）")
    else:
        out.append(f"✓ 地主是 {[0, 1, 2][snap.landlord]}（0=我 1=下家 2=上家）")
    out.append(("✓ 底牌已翻开" if snap.bottom_shown else "· 底牌还是牌背")
               + f"（白色占比 {getattr(screen, '_bottom_white', -1):.2f}）")
    out.append(f"· 本轮到我出手：{snap.my_turn}    结算页：{snap.result}")
    played = {k: fmt(v) for k, v in snap.table.items() if v}
    out.append(f"· 桌面亮着的牌：{played or '（无）'}")
    out.append(f"· 阶段判定：{AutoCoach.phase(snap)}"
               f"（idle=不在桌上 / bid=叫地主 / play=打牌中）")
    return out


def snapshot_of(screen: Screen, img: np.ndarray) -> Snapshot:
    return Snapshot(
        hand=screen.read_hand(img),
        counter=screen.read_counter(img),
        counter_ok=screen.counter_ok,
        my_turn=screen.my_turn(img),
        table={k: screen.read_table(img, k) for k in ("上家", "下家", "我")},
        landlord=screen.read_landlord(img),
        bottom_shown=screen.bottom_shown(img),
        result=screen.result_screen(img),
        dark=float(img.mean()) < 5.0,
    )


def watch(screen: Screen, n: int) -> int:
    """连抓 N 帧，看手牌张数是不是稳定——偶发漏读一眼就能看出来。"""
    print(f"连抓 {n} 帧（每帧间隔 0.6s，把手放在牌桌上别动）\n")
    last: list[int] = []
    miss = 0
    for i in range(n):
        time.sleep(0.6)
        img = screen.grab()
        snap = snapshot_of(screen, img)
        n_hand = len(snap.hand)
        flag = ""
        if last and n_hand < len(last):
            flag = f"  ← 比上一帧少了 {len(last) - n_hand} 张"
            miss += 1
        elif last and n_hand > len(last):
            flag = f"  ← 比上一帧多了 {n_hand - len(last)} 张"
        print(f"  #{i + 1:2d} 客户区 {getattr(screen, 'client_size', '?')}  "
              f"手牌 {n_hand:2d} 张  记牌器{'OK ' if snap.counter_ok else '无 '}  "
              f"{fmt(snap.hand)}{flag}")
        last = snap.hand
    print(f"\n抖动 {miss} 次。" + ("手牌张数只该减少；出现『多了』就是多认，"
                                  "出现『少了』要看是不是真出了牌。" if miss else "很稳。"))
    return 0


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    screen = Screen()
    if "--watch" in sys.argv:
        i = sys.argv.index("--watch")
        n = int(sys.argv[i + 1]) if len(sys.argv) > i + 1 else 12
        return watch(screen, n)
    if len(sys.argv) > 1:
        img = load(sys.argv[1])
        if img is None:
            print(f"读不了这个文件：{sys.argv[1]}")
            return 2
        src = sys.argv[1]
    else:
        img = screen.grab()
        src = f"live {getattr(screen, 'client_size', '?')}"
        cv2.imencode(".png", img)[1].tofile(str(OUT / "frame.png"))

    snap = snapshot_of(screen, img)

    print(f"== 画面来源：{src}")
    print(f"   截图尺寸 {img.shape[1]}x{img.shape[0]}   平均亮度 {img.mean():.1f}")
    zoom(img, HAND_BOX, 2, "hand")
    zoom(img, (60, COUNTER_ROW[0] - 30, 500, 90), 3, "counter")
    zoom(img, BOTTOM_BOX, 3, "bottom")
    zoom(img, PLAY_BTN_BOX, 3, "play_btn")
    for line in verdicts(snap, screen):
        print(line)
    print(f"\n裁剪图已存到 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
