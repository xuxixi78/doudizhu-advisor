"""AutoCoach 的手牌对齐逻辑：一帧读少了，能不能自己缓过来。

这条链路以前有个死锁：某一帧把 17 张读成 3 张 → 下一帧真读出 17 张时被
「多认就剔掉」削回 3 张 → 张数「没变」所以不 reset → 永久卡在 3 张。
日志里表现就是「明明满手牌，HUD 一直说要不起」。

    python tests\test_auto.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ddzcore.auto import AutoCoach, Snapshot          # noqa: E402
from ddzcore.cards import fmt, parse                   # noqa: E402

BRIGHT = np.full((810, 1440, 3), 120, dtype=np.uint8)   # 只要不是全黑就行


class FakeScreen:
    """把 read_* 的结果按帧喂进去，代替真实抓屏。"""

    def __init__(self, frames: list[list[int]], table: dict[str, list[int]] | None = None) -> None:
        self.frames = frames
        self.i = 0
        self.counter = {r: 2 for r in range(15)}
        self.counter_ok = True
        self.table = table or {}

    def _hand(self):
        hand = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        return list(hand)

    def grab(self):
        return BRIGHT

    def read_hand(self, _img):
        return self._hand()

    def read_counter(self, _img):
        return dict(self.counter)

    def my_turn(self, _img):
        return False

    def read_table(self, _img, who):
        return list(self.table.get(who, []))

    def read_landlord(self, _img):
        return None

    def bottom_shown(self, _img):
        return False

    def result_screen(self, _img):
        return False


def make(frames: list[list[int]], table: dict[str, list[int]] | None = None) -> AutoCoach:
    AutoCoach._load_engine = lambda self: None      # 不加载 DouZero 权重，测试只关心记账
    coach = AutoCoach(screen=FakeScreen(frames, table))
    coach.engine = "pimc"
    return coach


def run(coach: AutoCoach):
    return coach.snapshot_from(BRIGHT)


def case_recover_from_bad_frame() -> bool:
    """17 张 → 一帧误读 3 张 → 17 张，必须自愈。"""
    full = parse("3 4 6 7 7 7 8 10 Q Q K K A A 2 2 小王")
    coach = make([full, parse("K A 大王"), full])
    run(coach)
    bad = run(coach)
    good = run(coach)
    ok = len(good.hand) == 17 and coach.tracker.counts[0] == 17
    print(f"[{'v' if ok else 'x'}] 误读后自愈：误读帧 {len(bad.hand)} 张 → 恢复帧 "
          f"{len(good.hand)} 张，记账 {coach.tracker.counts[0]} 张")
    if ok:
        print(f"     {fmt(good.hand)}")
    return ok


def case_landlord_bottom_cards() -> bool:
    """地主拿底牌 17 → 20：三张底牌不能被当成「多认」剔掉。"""
    before = parse("3 4 5 6 7 8 9 10 J Q K A 2 2 2 小王 大王")
    after = parse("3 4 5 6 7 8 9 10 J Q K A 2 2 2 小王 大王 3 3 3")
    coach = make([before, after])
    run(coach)
    snap = run(coach)
    ok = len(snap.hand) == 20
    print(f"[{'v' if ok else 'x'}] 拿底牌 17→20：实得 {len(snap.hand)} 张（不能被当成多认削掉）")
    return ok


def case_in_round_misread_trimmed() -> bool:
    """局内多认一张：这一帧容忍，下一帧必须回到真实张数。

    这里刻意不去削「张数上涨」的帧——因为张数上涨也可能是拿底牌或上一帧读漏。
    容忍一帧的代价只是这一帧建议里多一张牌，下一帧就自己回来了；
    反过来削真牌的代价是永久卡死，两害相权取轻。
    """
    first = parse("3 4 5 6 7 8 9 10 J Q K A 2 2")
    over = parse("3 4 5 6 7 8 9 10 J Q K A 2 2 9")     # 多认一个 9
    coach = make([first, over, first])
    run(coach)
    run(coach)
    snap = run(coach)
    ok = len(snap.hand) == 14 and snap.hand.count(9) == 1
    print(f"[{'v' if ok else 'x'}] 局内多认一张后回正：实得 {len(snap.hand)} 张 {fmt(snap.hand)}")
    return ok


def case_table_half_read() -> bool:
    """对方那手牌只认到一半 → 必须标 table_bad，不能当成「桌上没牌」。

    这就是「地主出顺子，却建议你出对二」的现场：六连顺只看到五张，
    detect 组不成牌型，上层以为自由出牌。
    """
    hand = parse("3 4 4 5 5 6 6 8 9 10 J Q K A 2 2 小王")
    ok1 = True
    # 1) 只认到不连续的四张 —— 组不成牌型，必须拦下
    coach = make([hand], table={"下家": parse("5 6 7 9")})
    snap = run(coach)
    bad = getattr(snap, "table_bad", False)
    ok1 = bad
    print(f"[{'v' if bad else 'x'}] 半手牌被拦下：table_bad={bad}")
    # 2) 完整顺子 —— 正常识别，不能误拦
    coach2 = make([hand], table={"下家": parse("4 5 6 7 8")})
    snap2 = run(coach2)
    ok2 = not getattr(snap2, "table_bad", True)
    print(f"[{'v' if ok2 else 'x'}] 完整顺子不误拦：table_bad={snap2.table_bad} "
          f"要压={coach2.build(snap2).last_combo().text() if coach2.build(snap2).last_combo() else None}")
    return ok1 and ok2


def case_free_play_after_two_passes() -> bool:
    """上家出顺子、两家都过、桌面空了 → 轮到我必须算「自由出牌」。

    旧逻辑只在「最后出牌的是我自己」时才这么判，于是「上家出 → 下家过 → 我过」
    之后 HUD 仍然拿上家那手当「要压」的牌，最后回你一句「要不起」，
    而游戏里其实随便出。
    """
    from ddzcore.combo import detect

    hand = parse("7 10 10 Q Q K A 2 2 小王")
    coach = make([hand], table={})          # 桌面已经空了
    run(coach)
    combo = detect(parse("3 4 5 6 7 8 9"))
    coach.tracker.history.append((2, combo))   # 上家那手还挂在账上
    coach.tracker.counts[2] = 7
    snap = Snapshot(hand=hand, my_turn=True, table={}, landlord=2)
    st = coach.build(snap)
    last = st.last_combo()
    ok = last is None
    print(f"[{'v' if ok else 'x'}] 两家都过后自由出牌：last="
          f"{last.text() if last else 'None（自由出牌）'}")

    # 桌面上还亮着牌时必须继续「要压」
    snap2 = Snapshot(hand=hand, my_turn=True,
                     table={"上家": parse("3 4 5 6 7 8 9")}, landlord=2)
    st2 = coach.build(snap2)
    last2 = st2.last_combo()
    ok2 = last2 is not None and last2.text() == "顺子[3 4 5 6 7 8 9]"
    print(f"[{'v' if ok2 else 'x'}] 桌面还亮着时仍要压：last="
          f"{last2.text() if last2 else 'None'}")
    return ok and ok2


def main() -> int:
    results = [case_landlord_bottom_cards(), case_in_round_misread_trimmed(),
               case_recover_from_bad_frame(), case_table_half_read(),
               case_free_play_after_two_passes()]
    print(f"\n{sum(results)}/{len(results)} 通过")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
