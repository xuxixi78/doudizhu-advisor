"""三个座位的通用出牌策略：模拟里每个人都按这套打，也是最终建议的先验。

农民配合的四条规矩都在这里：
  1. 队友出的牌不抢（除非自己能一手走完）
  2. 队友只剩一两张时，其他人别压，让他走
  3. 地主只剩一两张时必须顶：宁可拆对子也不能放小牌
  4. 队友剩一张时，自己自由出牌要先送小单张给他过
"""
from __future__ import annotations

from .combo import Combo
from .state import is_teammate, side
from .tactics import FastHand, fast_beat

SAFE_TEAMMATE_CARDS = 3      # 队友剩这么少就别抢他的牌权
DANGER_COUNT = 2             # 对手剩这么少就算危险，必须顶


def _enemies(seat: int, landlord: int) -> list[int]:
    return [s for s in (0, 1, 2) if s != seat and side(s, landlord) != side(seat, landlord)]


def _mates(seat: int, landlord: int) -> list[int]:
    return [s for s in (0, 1, 2) if s != seat and side(s, landlord) == side(seat, landlord)]


def _danger(seat: int, hands: dict[int, FastHand], landlord: int) -> int:
    """对手最少还剩几张。"""
    return min((hands[s].total for s in _enemies(seat, landlord) if s in hands), default=99)


def _mate_low(seat: int, hands: dict[int, FastHand], landlord: int) -> int:
    return min((hands[s].total for s in _mates(seat, landlord) if s in hands), default=99)


def _min_single(hand: FastHand) -> Combo | None:
    if not hand.cnt:
        return None
    r = min(hand.cnt)
    return Combo("single", r, (r,))


def _beats(hand: FastHand, last: Combo) -> Combo | None:
    return fast_beat(hand.cards(), last)


def _free_play(hand: FastHand, seat: int, hands: dict[int, FastHand], landlord: int) -> Combo:
    """自由出牌怎么选。"""
    # 队友只剩一张 → 送小单张
    if _mate_low(seat, hands, landlord) == 1:
        single = _min_single(hand)
        if single is not None and hand.total > 1:
            return single
    plan = hand.plan()
    # 对手快走完 → 别出单张给他过
    if _danger(seat, hands, landlord) <= 1:
        for combo in plan:
            if combo.kind != "single":
                return combo
    return plan[0]


def _follow(hand: FastHand, seat: int, last: Combo, owner: int,
            hands: dict[int, FastHand], landlord: int) -> Combo | None:
    """跟牌怎么选。"""
    beat = _beats(hand, last)
    if beat is None:
        return None
    if beat.size == hand.total:              # 能一手走完就走
        return beat

    if is_teammate(seat, owner, landlord):
        # 队友出的牌
        if _danger(seat, hands, landlord) <= DANGER_COUNT:
            return beat                       # 地主快走完，得顶住
        if hands[owner].total <= SAFE_TEAMMATE_CARDS:
            return None                       # 让队友走
        if last.main >= 12:                   # 队友甩的是 2 或王，没必要压
            return None
        return None

    # 对手出的牌
    if beat.is_bomb and _danger(seat, hands, landlord) > 3:
        return None                           # 没到残局不扔炸弹
    return beat


def choose(hand: FastHand, seat: int, last: Combo | None, owner: int | None,
           hands: dict[int, FastHand], landlord: int) -> Combo | None:
    """轮到 seat 出牌时的选择；返回 None 表示过。"""
    free = last is None or owner == seat
    if free:
        return _free_play(hand, seat, hands, landlord)
    return _follow(hand, seat, last, owner, hands, landlord)
