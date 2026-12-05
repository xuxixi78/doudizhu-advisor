"""手牌拆分：把一手牌拆成尽可能少的几手出完。

斗地主的核心评估量是"还要出几手"。拆分手数越少，牌越好走。
这里用 DFS + 剪枝求精确解：每层只枚举"包含当前最小牌"的组合（最小牌必须
被某一手带走，这是完备剪枝），复杂度因此从指数级降到可接受范围。
"""
from __future__ import annotations

import time
from collections import Counter
from functools import lru_cache

from .cards import RANK_CAPACITY
from .combo import Combo
from .gen import all_combos

NODE_BUDGET = 40000          # 单次拆分最多展开的节点数
TIME_BUDGET = 0.12           # 单次拆分的时间上限（秒）


def _to_tuple(cnt: dict[int, int]) -> tuple[int, ...]:
    out: list[int] = []
    for r in sorted(cnt):
        out.extend([r] * cnt[r])
    return tuple(out)


def _strip(hand: tuple[int, ...], combo: Combo) -> tuple[int, ...] | None:
    cnt = Counter(hand)
    for r in combo.cards:
        if cnt[r] <= 0:
            return None
        cnt[r] -= 1
    return tuple(r for r in sorted(cnt) for _ in range(cnt[r]))


@lru_cache(maxsize=8192)
def _combos_with(hand: tuple[int, ...], rank: int) -> tuple[Combo, ...]:
    """包含指定 rank 的全部动作。"""
    return tuple(m for m in all_combos(hand) if rank in m.cards)


@lru_cache(maxsize=8192)
def _greedy_upper(hand: tuple[int, ...]) -> tuple[Combo, ...]:
    """贪心上界：每次挑"张数最多、牌型最整"的一手，用于 DFS 剪枝。"""
    rest = list(hand)
    out: list[Combo] = []
    while rest:
        moves = all_combos(rest)
        if not moves:
            break
        best = max(moves, key=lambda m: (m.size, -m.main))
        out.append(best)
        rest = list(_strip(tuple(rest), best) or [])
    return tuple(out)


class _Search:
    def __init__(self) -> None:
        self.best: tuple[Combo, ...] = ()
        self.nodes = 0
        self.deadline = 0.0
        self.aborted = False

    def run(self, hand: tuple[int, ...]) -> None:
        self.best = _greedy_upper(hand)
        self.deadline = time.perf_counter() + TIME_BUDGET
        self._dfs(hand, ())
        if not self.best:
            self.best = tuple(Combo("single", r, (r,)) for r in hand)

    def _dfs(self, rest: tuple[int, ...], used: tuple[Combo, ...]) -> None:
        self.nodes += 1
        if self.aborted:
            return
        if self.nodes > NODE_BUDGET or time.perf_counter() > self.deadline:
            self.aborted = True
            return
        if not rest:
            if len(used) < len(self.best):
                self.best = used
            return
        if len(used) + 1 >= len(self.best):
            return
        rank = rest[0]
        for combo in _combos_with(rest, rank):
            nxt = _strip(rest, combo)
            if nxt is None:
                continue
            if not nxt:
                self._dfs((), used + (combo,))
                continue
            self._dfs(nxt, used + (combo,))


def best_split(hand) -> list[Combo]:
    """返回手数最少的拆分方案（按出牌优先级排好）。"""
    hand = tuple(sorted(hand))
    if not hand:
        return []
    s = _Search()
    s.run(hand)
    return sorted(s.best, key=lambda m: (m.main, m.size))


def hands_left(hand) -> int:
    """还要出几手（建议与评估的通用指标）。"""
    return len(best_split(hand))


def split_strength(hand) -> float:
    """牌力评分：手数越少、大牌越多，分越高。叫地主和残局都用它。"""
    if not hand:
        return 0.0
    cnt = Counter(hand)
    score = 14.0 - hands_left(hand) * 1.6
    score += 2.0 * cnt[14] + 1.2 * cnt[13]                 # 王
    score += 1.4 * cnt[12]                                 # 2
    score += 1.0 * cnt[11] + 0.6 * cnt[10]                 # A K
    score += 2.4 * sum(1 for r in RANK_CAPACITY if cnt[r] == 4 and r < 13)
    return round(score, 2)


def bid_score(hand) -> float:
    """叫地主用的牌力分：王、2、炸弹、手数四样加权。

    尺度：>=7 该叫，>=4.5 可以叫，再低就别叫。
    """
    if not hand:
        return 0.0
    cnt = Counter(hand)
    score = 0.0
    score += 3.0 * cnt[14] + 2.0 * cnt[13]                 # 大王 / 小王
    if cnt[14] and cnt[13]:
        score += 2.0                                       # 王炸额外加成
    score += 1.2 * cnt[12]                                 # 2
    score += 0.4 * cnt[11] + 0.25 * cnt[10]                # A K
    score += 2.5 * sum(1 for r in range(13) if cnt[r] == 4)
    score += max(0, 7 - hands_left(hand)) * 0.7            # 手数少 = 好走
    return round(score, 2)
