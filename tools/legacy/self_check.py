"""修完后的自检：底牌判定、要不起、提示留存、阶段判断。"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ddzcore.auto import AutoCoach, Snapshot        # noqa: E402
from ddzcore.cards import parse                    # noqa: E402
from ddzcore.search import suggest                 # noqa: E402
from ddzcore.state import GameState                # noqa: E402
from ddzcore.vision import Screen                  # noqa: E402

SHOT = Path(r"E:\游戏开发\doudizhu-ai\logs\live_now.png")


def test_bottom() -> None:
    img = cv2.imdecode(np.fromfile(str(SHOT), dtype=np.uint8), cv2.IMREAD_COLOR)
    screen = Screen(image=img)
    print("底牌翻开(应为 True):", screen.bottom_shown(img))


def test_cannot_beat() -> None:
    st = GameState(my_hand=parse("3 4 5 6 7 8 9 10 J Q K A 2 2"), landlord_seat=1,
                   counts=[13, 17, 15])
    st.push(2, parse("小王 大王"))          # 王炸，谁都压不住
    adv = suggest(st, samples=20, seed=1)
    print("面对王炸 ->", adv.headline(), "| cannot =", adv.cannot)
    print("  理由:", adv.reason)


def test_can_pass() -> None:
    st = GameState(my_hand=parse("3 4 5 6 7 8 9 10 J Q K A 2 2"), landlord_seat=1,
                   counts=[13, 17, 15])
    st.push(2, parse("88"))
    adv = suggest(st, samples=20, seed=1)
    print("面对对子 88 ->", adv.headline(), "| cannot =", adv.cannot)


def test_phase() -> None:
    cases = [
        ("空牌", Snapshot(hand=[]), "idle"),
        ("叫牌(17张+外面37+无标记)", Snapshot(
            hand=parse("3 4 5 6 7 8 9 10 J Q K A 2 2 2 小王 大王"),
            counter={r: 4 for r in range(11)} | {11: 4, 12: 3, 13: 1, 14: 0}), "bid"),
        ("底牌翻开", Snapshot(
            hand=parse("3 4 5 6 7 8 9 10 J Q K A 2 2 2 小王 大王"),
            counter={r: 4 for r in range(11)} | {11: 4, 12: 3, 13: 1, 14: 0},
            bottom_shown=True), "play"),
        ("我 20 张", Snapshot(
            hand=parse("3 4 5 6 7 8 9 10 J Q K A 2 2 2 小王 大王 3 3 3"),
            counter={r: 4 for r in range(11)} | {11: 4, 12: 2, 13: 1, 14: 0}), "play"),
    ]
    for name, snap, want in cases:
        got = AutoCoach.phase(snap)
        print(f"  {name:26} -> {got:5} {'v' if got == want else 'x 期望 ' + want}")


if __name__ == "__main__":
    test_bottom()
    test_cannot_beat()
    test_can_pass()
    test_phase()
