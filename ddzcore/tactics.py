"""快速战术：模拟里每回合都要"求一手能压过的最小牌"。

全枚举一次几百个组合，rollout 跑不动，所以这里用计数直接构造：
O(15) 找同牌型更大的最小解，找不到再考虑炸弹。策略偏保守：能不上炸弹就不上。
"""
from __future__ import annotations

from collections import Counter

from .cards import CHAIN_MAX, JOKER_BIG, JOKER_SMALL
from .combo import Combo


def _wings(cnt: Counter, exclude: set[int], k: int, pair: bool) -> list[int] | None:
    need = k
    out: list[int] = []
    for r in sorted(cnt):
        if r in exclude:
            continue
        unit = 2 if pair else 1
        if cnt[r] < unit:
            continue
        take = min(cnt[r] // unit, need)
        out.extend([r] * (take * unit))
        need -= take
        if need == 0:
            break
    return sorted(out) if need == 0 else None


def _straight_chain(cnt: Counter, length: int, min_main: int, need: int) -> list[int] | None:
    for start in range(0, CHAIN_MAX - length + 2):
        end = start + length - 1
        if end <= min_main:
            continue
        chain = list(range(start, end + 1))
        if all(cnt[r] >= need for r in chain):
            return chain
    return None


def fast_beat(hand, last: Combo) -> Combo | None:
    """构造压过 last 的最小一手；无解返回 None。"""
    cnt = Counter(hand)
    kind, main, size = last.kind, last.main, last.size

    if kind == "single":
        for r in range(main + 1, 15):
            if cnt[r]:
                return Combo("single", r, (r,))
    elif kind == "pair":
        for r in range(main + 1, 13):
            if cnt[r] >= 2:
                return Combo("pair", r, (r, r))
    elif kind == "trio":
        for r in range(main + 1, 13):
            if cnt[r] >= 3:
                return Combo("trio", r, (r, r, r))
    elif kind in ("trio_single", "trio_pair"):
        for r in range(main + 1, 13):
            if cnt[r] < 3:
                continue
            w = _wings(cnt, {r}, 1, kind == "trio_pair")
            if w:
                return Combo(kind, r, tuple(sorted((r, r, r, *w))))
    elif kind == "straight":
        chain = _straight_chain(cnt, size, main, 1)
        if chain:
            return Combo("straight", chain[-1], tuple(chain))
    elif kind == "pair_straight":
        chain = _straight_chain(cnt, size // 2, main, 2)
        if chain:
            return Combo("pair_straight", chain[-1],
                         tuple(r for r in chain for _ in range(2)))
    elif kind in ("plane", "plane_single", "plane_pair"):
        groups = size if kind == "plane" else (size // 4 if kind == "plane_single" else size // 5)
        chain = _straight_chain(cnt, groups, main, 3)
        if chain:
            triple = tuple(r for r in chain for _ in range(3))
            if kind == "plane":
                return Combo("plane", chain[-1], triple)
            w = _wings(cnt, set(chain), groups, kind == "plane_pair")
            if w:
                return Combo(kind, chain[-1], tuple(sorted(triple + tuple(w))))
    elif kind in ("four_two", "four_two_pair"):
        for r in range(main + 1, 13):
            if cnt[r] < 4:
                continue
            w = _wings(cnt, {r}, 2, kind == "four_two_pair")
            if w:
                return Combo(kind, r, tuple(sorted((r, r, r, r, *w))))

    if kind not in ("bomb", "rocket"):
        for r in range(0, 13):
            if cnt[r] == 4:
                return Combo("bomb", r, (r, r, r, r))
    elif kind == "bomb":
        for r in range(main + 1, 13):
            if cnt[r] == 4:
                return Combo("bomb", r, (r, r, r, r))

    if cnt[JOKER_SMALL] and cnt[JOKER_BIG]:
        return Combo("rocket", JOKER_BIG, (JOKER_SMALL, JOKER_BIG))
    return None


def quick_split(cards) -> list[Combo]:
    """贪心拆分，跑模拟用（微秒级，不做搜索）。顺序：炸弹 → 顺子 → 连对 → 飞机 → 三张 → 对子 → 单张。"""
    cnt = Counter(cards)
    out: list[Combo] = []

    for r in range(13):
        if cnt[r] == 4:
            out.append(Combo("bomb", r, (r, r, r, r)))
            cnt[r] = 0
    if cnt[JOKER_SMALL] and cnt[JOKER_BIG]:
        out.append(Combo("rocket", JOKER_BIG, (JOKER_SMALL, JOKER_BIG)))
        cnt[JOKER_SMALL] = cnt[JOKER_BIG] = 0

    def take_chain(need: int, min_len: int, kind: str, label: str) -> None:
        while True:
            best: list[int] = []
            start = 0
            while start <= CHAIN_MAX:
                if cnt[start] < need:
                    start += 1
                    continue
                end = start
                while end + 1 <= CHAIN_MAX and cnt[end + 1] >= need:
                    end += 1
                if end - start + 1 > len(best):
                    best = list(range(start, end + 1))
                start = end + 1
            if len(best) < min_len:
                return
            for r in best:
                cnt[r] -= need
            cards_ = [r for r in best for _ in range(need)]
            out.append(Combo(kind, best[-1], tuple(cards_)))

    take_chain(1, 5, "straight", "顺子")
    take_chain(2, 3, "pair_straight", "连对")
    take_chain(3, 2, "plane", "飞机")

    for r in range(15):
        while cnt[r] >= 3:
            w = _wings(cnt, {r}, 1, False)
            body = (r, r, r)
            if w:
                out.append(Combo("trio_single", r, tuple(sorted(body + tuple(w)))))
                cnt[w[0]] -= 1
            else:
                out.append(Combo("trio", r, body))
            cnt[r] -= 3
        while cnt[r] >= 2:
            out.append(Combo("pair", r, (r, r)))
            cnt[r] -= 2
        while cnt[r] >= 1:
            out.append(Combo("single", r, (r,)))
            cnt[r] -= 1
    return sorted(out, key=lambda m: (m.main, m.size))


class FastHand:
    """模拟用的手牌：维护计数 + 贪心拆分缓存。"""

    __slots__ = ("cnt", "total", "_plan")

    def __init__(self, cards) -> None:
        self.cnt: Counter = Counter(cards)
        self.total: int = sum(self.cnt.values())
        self._plan: list[Combo] = quick_split(cards) if cards else []

    def cards(self) -> tuple[int, ...]:
        return tuple(r for r in sorted(self.cnt) for _ in range(self.cnt[r]))

    def remove(self, combo: Combo) -> None:
        for r in combo.cards:
            self.cnt[r] -= 1
            if self.cnt[r] <= 0:
                del self.cnt[r]
        self.total -= combo.size
        self._plan = [m for m in self._plan
                      if all(self.cnt.get(r, 0) >= m.cards.count(r) for r in set(m.cards))]

    def plan(self) -> list[Combo]:
        if not self._plan:
            self._plan = quick_split(self.cards())
        return self._plan

    def play_free(self) -> Combo:
        """自由出牌：从拆分方案里拿第一手还在手上的。"""
        return self.plan()[0]

    def beat(self, last: Combo) -> Combo | None:
        return fast_beat(self.cards(), last)
