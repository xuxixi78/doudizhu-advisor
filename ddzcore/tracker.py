"""对局追踪：记住每一手谁出了什么，维护准确的剩余张数。

画面每帧只给"当前状态"，牌一出手就消失。所以必须自己记账：
  - 我的手牌变少 → 差集就是我刚出的牌
  - 某家出牌区出现新内容 → 就是他新出的一手
记满一整局，才有"谁还剩几张、谁出过什么牌型"这种信息可用。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .cards import RANK_NAMES
from .combo import KIND_NAMES, Combo, detect

SEATS = {"我": 0, "下家": 1, "上家": 2}
NAMES = {0: "我", 1: "下家", 2: "上家"}
START_COUNTS = {0: 20, 1: 20, 2: 20}


@dataclass
class Tracker:
    landlord: int = 1
    counts: list[int] = field(default_factory=lambda: [17, 17, 17])
    history: list[tuple[int, Combo]] = field(default_factory=list)
    played: Counter = field(default_factory=Counter)
    last_hand: list[int] = field(default_factory=list)
    last_table: dict[int, tuple] = field(default_factory=dict)
    started: bool = False
    turn: int = 0
    passes: list[tuple[int, Combo]] = field(default_factory=list)   # (谁过了, 当时压不动的牌)

    # ---------- 开一局 ----------
    def reset(self, hand: list[int], landlord: int) -> None:
        self.landlord = landlord
        self.history.clear()
        self.played.clear()
        self.last_table.clear()
        self.passes.clear()
        self.turn = landlord
        self.last_hand = list(hand)
        self.counts = [17, 17, 17]
        self.counts[0] = len(hand)
        self.counts[landlord] = 20 if landlord != 0 else len(hand)
        self.started = True

    def set_landlord(self, seat: int) -> None:
        """地主认出来了（或者改主意了）：按已出的牌重算三家张数。"""
        if seat == self.landlord:
            return
        self.landlord = seat
        base = [17, 17, 17]
        base[seat] = 20
        for s, combo in self.history:
            base[s] -= combo.size
        if self.last_hand:
            base[0] = len(self.last_hand)
        self.counts = [max(0, n) for n in base]
        self.turn = (self.history[-1][0] + 1) % 3 if self.history else seat

    # ---------- 过牌推理 ----------
    def _last_combo(self) -> Combo | None:
        return self.history[-1][1] if self.history else None

    def _skip_to(self, seat: int) -> list[str]:
        """把 turn 推进到 seat；路上被跳过的都算过牌。

        过牌也要写进 history——DouZero 的 LSTM 靠完整的动作序列做记忆，
        少一个 pass 它的特征就偏了。
        """
        events: list[str] = []
        for _ in range(3):
            if self.turn == seat:
                break
            last = self._last_combo()
            if last is not None:
                self.passes.append((self.turn, last))
                events.append(f"{NAMES[self.turn]}过（压不住 {last.short()}）")
            self.history.append((self.turn, None))
            self.turn = (self.turn + 1) % 3
        return events

    # ---------- 每帧观察 ----------
    def observe(self, snap) -> list[str]:
        """用一帧画面更新记录，返回这一帧新发生的事。"""
        if not snap.hand:
            if self.started:
                self.started = False
            return []

        if not self.started or not self.last_hand:
            self.reset(snap.hand, snap.landlord if snap.landlord is not None else self.landlord)
            return ["新一局"]

        events: list[str] = []
        if len(snap.hand) < len(self.last_hand):
            diff = Counter(self.last_hand)
            diff.subtract(Counter(snap.hand))
            cards = [r for r, n in diff.items() for _ in range(max(0, n))]
            combo = detect(cards) if cards else None
            if combo:
                events += self._skip_to(0)
                self.history.append((0, combo))
                self.played.update(cards)
                self.turn = 1
                events.append(f"我出 {combo.short()}")
        self.last_hand = list(snap.hand)
        self.counts[0] = len(snap.hand)

        for name, seat in SEATS.items():
            if seat == 0:
                continue
            cards = tuple(sorted(snap.table.get(name) or []))
            prev = self.last_table.get(seat, ())
            if cards and cards != prev:
                combo = detect(list(cards))
                if combo:
                    events += self._skip_to(seat)
                    self.history.append((seat, combo))
                    self.counts[seat] = max(0, self.counts[seat] - combo.size)
                    self.played.update(cards)
                    self.turn = (seat + 1) % 3
                    events.append(f"{name}出 {combo.short()}")
            self.last_table[seat] = cards
        return events

    # ---------- 查询 ----------
    def first_actor(self) -> int | None:
        """整局第一个出牌的人——斗地主永远是地主先出，这是最硬的判据。"""
        return self.history[0][0] if self.history else None

    def last_combo(self) -> Combo | None:
        for seat, combo in reversed(self.history):
            return combo
        return None

    def last_owner(self) -> int | None:
        return self.history[-1][0] if self.history else None

    def shapes_of(self, seat: int) -> str:
        """这家出过哪些牌型，按次数排。"""
        kinds = Counter(c.kind for s, c in self.history if s == seat and c is not None)
        if not kinds:
            return "—"
        return " ".join(f"{KIND_NAMES[k]}×{n}" for k, n in kinds.most_common(3))

    def recent(self, n: int = 4) -> str:
        rows = []
        for seat, combo in self.history[-n:]:
            if combo is None:
                continue
            rows.append(f"{NAMES[seat]}:{combo.short()}")
        return " | ".join(rows) if rows else ""

    def hand_hint(self, seat: int) -> str:
        """根据剩余张数和出过的牌型，猜对面大概是什么。张数多时不瞎猜。"""
        total = self.counts[seat]
        if total <= 0:
            return "已出完"
        kinds = [c.kind for s, c in self.history if s == seat and c is not None]
        if total == 1:
            return "单张"
        if total == 2:
            return "对子" if "pair" in kinds else "两张"
        if total == 3:
            return "可能三张" if ("trio" in kinds or "trio_pair" in kinds) else "三张"
        if total == 4:
            return "可能两对" if kinds.count("pair") >= 2 else "四张"
        return ""

    def summary(self) -> str:
        parts = []
        for seat in (1, 2):
            mark = "地主" if seat == self.landlord else "农民"
            hint = self.hand_hint(seat)
            tail = f"·{hint}" if hint else ""
            parts.append(f"{NAMES[seat]}·{mark}{self.counts[seat]}{tail}")
        return "   ".join(parts)


def unseen_from(counter: dict[int, int]) -> str:
    return " ".join(f"{RANK_NAMES[r]}×{counter[r]}"
                    for r in sorted(counter, reverse=True) if counter[r] > 0)
