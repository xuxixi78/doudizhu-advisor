"""对局状态与记牌：外面还剩什么牌，谁手里还有几张。

座位约定：0 = 我，1 = 我下家（右手边），2 = 我上家（左手边）。
出牌顺序：0 → 1 → 2 → 0。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .cards import RANK_CAPACITY, RANK_NAMES
from .combo import Combo, detect


@dataclass
class Played:
    """一条出牌记录；combo=None 表示这一轮过牌。"""
    seat: int
    combo: Combo | None


@dataclass
class GameState:
    my_hand: list[int] = field(default_factory=list)
    my_role: str = "farmer"          # landlord / farmer
    landlord_seat: int = 1
    counts: list[int] = field(default_factory=lambda: [17, 17, 17])
    history: list[Played] = field(default_factory=list)
    first_seat: int = 0              # 这一局第一个出牌的人（永远是地主）
    counter: dict[int, int] | None = None   # 游戏记牌器读数：rank -> 外面还剩几张

    # ---------- 派生信息 ----------
    def played_ranks(self) -> list[int]:
        return [r for p in self.history if p.combo for r in p.combo.cards]

    def unseen(self) -> dict[int, int]:
        """外面还有的牌。有记牌器读数就以它为准，否则靠手牌和出牌记录反推。"""
        if self.counter:
            return {r: v for r, v in self.counter.items() if v > 0}
        left = {r: RANK_CAPACITY[r] for r in range(15)}
        for r in self.my_hand:
            left[r] -= 1
        for r in self.played_ranks():
            left[r] -= 1
        return {r: v for r, v in left.items() if v > 0}

    def unseen_text(self) -> str:
        left = self.unseen()
        return " ".join(f"{RANK_NAMES[r]}×{left[r]}" for r in sorted(left))

    def next_seat(self) -> int:
        if not self.history:
            return self.first_seat
        return (self.history[-1].seat + 1) % 3

    def is_my_turn(self) -> bool:
        return self.next_seat() == 0

    def last_owner(self) -> int | None:
        for p in reversed(self.history):
            if p.combo is not None:
                return p.seat
        return None

    def last_combo(self) -> Combo | None:
        """需要压的牌；None 表示自由出牌。"""
        for p in reversed(self.history):
            if p.combo is None:
                continue
            return None if p.seat == self.next_seat() else p.combo
        return None

    # ---------- 操作 ----------
    def push(self, seat: int, cards) -> Combo:
        combo = detect(cards)
        if combo is None:
            raise ValueError(f"不是合法牌型：{sorted(cards)}")
        self.history.append(Played(seat, combo))
        self.counts[seat] = max(0, self.counts[seat] - combo.size)
        if seat == 0:
            for r in cards:
                self.my_hand.remove(r)
        return combo

    def push_pass(self, seat: int) -> None:
        self.history.append(Played(seat, None))

    def rewind(self) -> None:
        """撤销最后一手（录错牌时用）。"""
        if not self.history:
            return
        p = self.history.pop()
        if p.combo is not None:
            self.counts[p.seat] += p.combo.size
            if p.seat == 0:
                self.my_hand.extend(p.combo.cards)
                self.my_hand.sort()

    def reset(self) -> None:
        self.history.clear()
        self.counts = [17, 17, 17]
        self.my_hand.clear()


def side(seat: int, landlord_seat: int) -> str:
    return "landlord" if seat == landlord_seat else "farmer"


def is_teammate(a: int, b: int, landlord_seat: int) -> bool:
    return a != b and side(a, landlord_seat) == side(b, landlord_seat)
